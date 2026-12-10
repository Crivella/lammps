// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Roy Pollock (LLNL), Paul Crozier (SNL)
     per-atom energy/virial & group/group energy/force added by Stan Moore (BYU)
     analytic diff (2 FFT) option added by Rolf Isele-Holder (Aachen University)
     triclinic added by Stan Moore (SNL)
------------------------------------------------------------------------- */

#include "pppm_maze.h"

#include "angle.h"
#include "atom.h"
#include "bond.h"
#include "domain.h"
#include "error.h"
#include "fft3d_wrap.h"
#include "force.h"
#include "grid3d.h"
#include "math_const.h"
#include "math_special.h"
#include "memory.h"
#include "neighbor.h"
#include "pair.h"
#include "remap_wrap.h"

#include <iostream>
#include <cmath>
#include <cstring>
#include <vector>

using namespace std;
using namespace LAMMPS_NS;
// using namespace MathConst;
// using namespace MathSpecial;

static constexpr FFT_SCALAR ZEROF = 0.0;

#define LCG_MAX_ITER 100000

PPPM_MAZE::PPPM_MAZE(LAMMPS *lmp) : PPPM(lmp), 
  gc_lcg(nullptr), gc_lcg_buf1(nullptr), gc_lcg_buf2(nullptr),
  // laplace_filtered(nullptr),
  laplace_tmp(nullptr),
  // lcg_brick_in(nullptr),
  lcg_brick_tmp(nullptr),
  prev_phi(nullptr), curr_phi(nullptr), y(nullptr),
  r(nullptr), p(nullptr), Ap(nullptr),
  smooth_kernel(nullptr)
{
  triclinic_support = 0;    // PPPM_MAZE does not support triclinic geometries
  if (differentiation_flag != 0) {
    error->all(FLERR, "PPPM_MAZE does not support IK differentiation");
  }
  // if (domain->triclinic) {
  //   error->all(FLERR, "PPPM_MAZE does not support triclinic geometries");
  // }
  boxlo = domain->boxlo;
  if (domain->dimension != 3) {
    error->all(FLERR, "PPPM_MAZE only supports 3D simulations");
  }
  if (domain->xperiodic != 1 || domain->yperiodic != 1 || domain->zperiodic != 1) {
    error->all(FLERR, "PPPM_MAZE only supports fully periodic simulations");
  }
  if (boxlo[0] != boxlo[1] || boxlo[0] != boxlo[2]) {
    error->all(FLERR, "PPPM_MAZE only supports cubic simulation boxes");
  }
}

void PPPM_MAZE::init()
{
  // call base class init
  PPPM::init();

}

void PPPM_MAZE::settings(int narg, char **arg)
{
  if (narg < 1)
    utils::missing_cmd_args(FLERR, fmt::format("kspace_style {}", force->kspace_style), error);

  accuracy_relative = fabs(utils::numeric(FLERR,arg[0],false,lmp));
  if (accuracy_relative > 1.0)
    error->all(FLERR, 1, "Invalid relative accuracy {:g} for kspace_style {}",
               accuracy_relative, force->kspace_style);

  if (narg > 1) {
    lcg_tol = fabs(utils::numeric(FLERR,arg[1],false,lmp));
  } else {
    lcg_tol = 1.0e-1; // default value
  }
  if (narg > 2) {
    smooth_sigma = fabs(utils::numeric(FLERR,arg[2],false,lmp));
  } else {
    smooth_sigma = 1.0; // default value
  }
  if (narg > 3) {
    do_pppm_compute = utils::numeric(FLERR,arg[3],false,lmp);
  } else {
    do_pppm_compute = 1; // default value
  }
  if (narg > 4) {
    do_renormalize = utils::numeric(FLERR,arg[4],false,lmp);
  } else {
    do_renormalize = 0; // default value
  }
  if (narg > 5) {
    do_smooth = utils::numeric(FLERR,arg[5],false,lmp);
  } else {
    do_smooth = 0; // default value
  }
  if (narg > 6) {
    n_lcg = utils::numeric(FLERR,arg[6],false,lmp);
  } else {
    n_lcg = -1; // default value
  }
}

void PPPM_MAZE::set_grid_global()
{
  PPPM::set_grid_global();

  if (n_lcg > 0) {
    nx_pppm = ny_pppm = nz_pppm = n_lcg;
  }
}

void PPPM_MAZE::allocate()
{
  // call base class allocate
  PPPM::allocate();

  // n_lcg = 40;

  nzlo_lcg_in = nzlo_in;
  nzhi_lcg_in = nzhi_in;
  nylo_lcg_in = nylo_in;
  nyhi_lcg_in = nyhi_in;
  nxlo_lcg_in = nxlo_in;
  nxhi_lcg_in = nxhi_in;

  nzlo_lcg_out = nzlo_out;
  nzhi_lcg_out = nzhi_out;
  nylo_lcg_out = nylo_out;
  nyhi_lcg_out = nyhi_out;
  nxlo_lcg_out = nxlo_out;
  nxhi_lcg_out = nxhi_out;
  gc_lcg = gc;  // Use the same grid as the PPPM grid for now
  gc_lcg_buf1 = gc_buf1;
  gc_lcg_buf2 = gc_buf2;

  // gc_lcg = new Grid3d(lmp, world, nx_pppm, ny_pppm, nz_pppm);
  // // gc_lcg = new Grid3d(lmp, world, n_lcg, n_lcg, n_lcg);
  // // std::cout << "PPPM_MAZE: Allocating LCG grid with dimensions: "
  // //           << nx_pppm << " x " << ny_pppm << " x " << nz_pppm << std::endl << std::flush;
  // gc_lcg->set_stencil_grid(1, 1);  // 1 grid cell in each direction for ghost cells for LCG

  // gc_lcg->setup_grid(
  //   nxlo_lcg_in, nxhi_lcg_in, nylo_lcg_in, nyhi_lcg_in, nzlo_lcg_in, nzhi_lcg_in,
  //   nxlo_lcg_out, nxhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nzlo_lcg_out, nzhi_lcg_out
  //   // nxlo_lcg_in, nylo_lcg_in, nzlo_lcg_in,
  //   // nxhi_lcg_in, nyhi_lcg_in, nzhi_lcg_in,
  //   // nxlo_lcg_out, nylo_lcg_out, nzlo_lcg_out,
  //   // nxhi_lcg_out, nyhi_lcg_out, nzhi_lcg_out
  // );
  // gc_lcg->setup_comm(ngc_lcg_buf1, ngc_lcg_buf2);

  // if (nxlo_in != nxlo_lcg_in || nxhi_in != nxhi_lcg_in ||
  //     nylo_in != nylo_lcg_in || nyhi_in != nyhi_lcg_in ||
  //     nzlo_in != nzlo_lcg_in || nzhi_in != nzhi_lcg_in) {
  //   std::cout << "PPPM_MAZE: PPPM grid bounds: "
  //             << nxlo_in << " " << nxhi_in << " "
  //             << nylo_in << " " << nyhi_in << " "
  //             << nzlo_in << " " << nzhi_in << std::endl;
  //   std::cout << "PPPM_MAZE: LCG grid bounds: "
  //             << nxlo_lcg_in << " " << nxhi_lcg_in << " "
  //             << nylo_lcg_in << " " << nyhi_lcg_in << " "
  //             << nzlo_lcg_in << " " << nzhi_lcg_in << std::endl;
  //   error->all(FLERR, "PPPM_MAZE: LCG grid does not match PPPM grid");
  // }

  // memory->create(gc_lcg_buf1, ngc_lcg_buf1, "pppm_maze:gc_lcg_buf1");
  // memory->create(gc_lcg_buf2, ngc_lcg_buf2, "pppm_maze:gc_lcg_buf2");

  // allocate memory for previous and current electric field
  memory->create3d_offset(
    prev_phi, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:prev_phi"
  );
  memory->create3d_offset(
    curr_phi, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, 
    "pppm_maze:curr_phi"
  );
  // memory->create3d_offset(
  //   lcg_brick_in, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
  //   "pppm_maze:lcg_brick_in"
  // );
  memory->create3d_offset(
    lcg_brick_tmp, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:lcg_brick_tmp"
  );
  memory->create3d_offset(
    laplace_tmp, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:laplace_tmp"
  );
  memory->create3d_offset(
    y, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:y"
  );

  lcg_set(y, 0.0); // Set all elements of y to zero
  lcg_set(prev_phi, 0.0); // Set all elements of prev_phi to zero
  lcg_set(curr_phi, 0.0); // Set all elements of curr_phi to zero

  memory->create3d_offset(r, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:r");
  memory->create3d_offset(p, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:p");
  memory->create3d_offset(Ap, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:Ap");

  std::cout << "----------------------------------------" << std::endl;
  std::cout << "PPPM_MAZE: settings - accuracy_relative: " << accuracy_relative
            << ", lcg_tol: " << lcg_tol
            << ", smooth_sigma: " << smooth_sigma << std::endl
            << ", do_pppm_compute: " << do_pppm_compute
            << ", do_renormalize: " << do_renormalize
            << ", do_smooth: " << do_smooth << std::endl
            << ", n_lcg: " << n_lcg
            << std::endl;

  std::cout << "nxlo_in = " << nxlo_in << ", nxhi_in = " << nxhi_in << std::endl;
  std::cout << "nylo_in = " << nylo_in << ", nyhi_in = " << nyhi_in << std::endl;
  std::cout << "nzlo_in = " << nzlo_in << ", nzhi_in = " << nzhi_in << std::endl;

  std::cout << "nxlo_out = " << nxlo_out << ", nxhi_out = " << nxhi_out << std::endl;
  std::cout << "nylo_out = " << nylo_out << ", nyhi_out = " << nyhi_out << std::endl;
  std::cout << "nzlo_out = " << nzlo_out << ", nzhi_out = " << nzhi_out << std::endl;
  boxlo = domain->boxlo;
  for (int i=0; i<3; ++i) {
    std::cout << "Box dimension " << i << ": " << domain->boxlo[i] << " to " << domain->boxhi[i] << std::endl;
  }

  std::cout << "ngrid = " << ngrid << std::endl;

  int bytes = PPPM::memory_usage(); // call base class memory usage to account for new allocations
  std::cout << "PPPM_MAZE: Memory usage = " << bytes / (1024.0 * 1024.0) << " MB" << std::endl;
  std::cout << "----------------------------------------" << std::endl;

  // flush output to ensure that the above messages are printed before any potential errors occur
  std::cout << std::flush;
}

void PPPM_MAZE::deallocate()
{
  // std::cout << "PPPM_MAZE: Deallocating memory..." << std::endl;
  // call base class deallocate
  PPPM::deallocate();
  
  // delete gc_lcg;

  // memory->destroy(gc_lcg_buf1);
  // memory->destroy(gc_lcg_buf2);

  memory->destroy3d_offset(prev_phi, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(curr_phi, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  // memory->destroy3d_offset(lcg_brick_in, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(lcg_brick_tmp, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(laplace_tmp, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(y, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(r, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(p, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(Ap, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);

  memory->destroy(smooth_kernel);
}

void PPPM_MAZE::setup()
{
  // call base class setup
  PPPM::setup();

  set_smooth_kernel_gauss(); // Set the smooth kernel for charge distribution smoothing
  write_smooth_kernel_vtk(); // Write the smooth kernel to a VTK file for visualization

  // additional setup for PPPM_MAZE if needed
  std::cout << "PPPM_MAZE: Setup complete." << std::endl;
}

int wrap(int i, int n) {
  // return i;
  return i > n / 2 ? i - n : i;
}

void PPPM_MAZE::make_rho()
{
  // call base class make_rho
  PPPM::make_rho();

  if ( !do_pppm_compute ) {
    // For our formula i want q(r) not rho(r), to avoid having the 1/h^2 factor in the laplace operator
    // Renormalize done in verlet_poisson
    // if (do_renormalize) {
    //   lcg_dscal(1.0 / delvolinv, density_brick); // Scale density by inverse of cell volume
    // }

    // all procs communicate density values from their ghost cells
    //   to fully sum contribution in their 3d bricks
    // remap from 3d decomposition to FFT decomposition
      gc->reverse_comm(Grid3d::KSPACE,this,REVERSE_RHO,1,sizeof(FFT_SCALAR),
        gc_buf1,gc_buf2,MPI_FFT_SCALAR);
  }
}

void PPPM_MAZE::set_smooth_kernel_gauss()
{
  if (smooth_kernel) {
    return;
  }
  memory->create(smooth_kernel, 2*nfft_both, "pppm_maze:smooth_kernel");

  bigint ngridtotal = (bigint) nx_pppm * ny_pppm * nz_pppm;
  double scaleinv = 1.0/ngridtotal;

  boxlo = domain->boxlo;

  memset(&(density_brick[nzlo_out][nylo_out][nxlo_out]),0,
         ngrid*sizeof(FFT_SCALAR));

  double sigma = smooth_sigma * delxinv; // smoothing width in real space, can be adjusted
  double sigma2 = sigma * sigma;
  double alpha = 1.0 / (2.0 * sigma2); // smoothing parameter for Gaussian kernel

  std::cout << "PPPM_MAZE: Setting smooth kernel with sigma = " << sigma << ", alpha = " << alpha << std::endl;

  // Set a gaussian smooth kernel for P3M smoothing
  double norm = 0.0;
  double app;
  for (int k = nzlo_in; k <= nzhi_in; ++k) {
    int kk = wrap(k, nz_pppm);
    double dk = boxlo[2] + (kk + 0.0) * delzinv; // center of the grid cell in z
    for (int j = nylo_in; j <= nyhi_in; ++j) {
      int jj = wrap(j, ny_pppm);
      double dj = boxlo[1] + (jj + 0.0) * delyinv; // center of the grid cell in y
      for (int i = nxlo_in; i <= nxhi_in; ++i) {
        int ii = wrap(i, nx_pppm);
        double di = boxlo[0] + (ii + 0.0) * delxinv; // center of the grid cell in x
        // std::cout << "Setting smooth kernel at (" << i << ", " << j << ", " << k << ")" << std::endl;
        double dr2 = di * di + dj * dj + dk * dk;
        // alpha = 1 / (2 * sigma^2),  sigma = smoothing_sigma / delxinv (assuming uniform grid spacing)
        // alpha = 800.5; // smoothing parameter, can be adjusted
        app = exp(-alpha * dr2);
        density_brick[k][j][i] = app;
        norm += app;
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, &norm, 1, MPI_DOUBLE, MPI_SUM, world);
  std::cout << "PPPM_MAZE: Normalizing smooth kernel with total sum = " << norm << std::endl;
  lcg_dscal(1.0 / norm, density_brick); // Normalize the smooth kernel
  lcg_dscal(scaleinv, density_brick); // Normalize by total number of grid points

  brick2fft();

  // Do FFTs
  int n;

  // Transform gaussian smooth kernel to Fourier space
  n = 0;
  for (int i = 0; i < nfft; i++) {
    work1[n++] = density_fft[i];
    work1[n++] = ZEROF;
  }

  fft1->compute(work1,work1,FFT3d::FORWARD);

  // Store smooth kernel in Fourier space in smooth_kernel array
  // std::memcpy(smooth_kernel, work1, 2 * nfft_both * sizeof(FFT_SCALAR));
  for (int i = 0; i < 2*nfft; ++i) {
    smooth_kernel[i] = work1[i];  // Normalize by total number of grid points
  }
  // for (int i = 0; i < nfft; ++i) {
  //   smooth_kernel[2*i] = scaleinv;   // Test with uniform kernel
  //   smooth_kernel[2*i + 1] = ZEROF;  // Test with uniform kernel
  // }
}

void PPPM_MAZE::smooth_rho_gauss()
{
  int n;
  brick2fft();

  // Bring density values in complex space
  n = 0;
  for (int i = 0; i < nfft; i++) {
    work1[n++] = density_fft[i];
    work1[n++] = ZEROF;
  }
  
  fft1->compute(work1,work1,FFT3d::FORWARD);
  
  // Apply smooth kernel in Fourier space
  for (int i = 0; i < nfft; ++i) {
    double real_part = work1[2*i];
    double imag_part = work1[2*i + 1];
    double smooth_real = smooth_kernel[2*i];
    double smooth_imag = smooth_kernel[2*i + 1];

    // Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
    double new_real = real_part * smooth_real - imag_part * smooth_imag;
    double new_imag = real_part * smooth_imag + imag_part * smooth_real;

    work2[2*i] = new_real;
    work2[2*i + 1] = new_imag;
  }


  // Bring smoothed density back to real space
  fft2->compute(work2,work2,FFT3d::BACKWARD);

  // int flag = 0;
  // for (int i = 0; i < nfft; ++i) {
  //   if (std::abs(work2[2*i] - density_fft[i]) > 1e-9) {
  //     std::cout << "PPPM_MAZE: Smooth kernel application failed at index " << i << ": work2 = "
  //       << work2[2*i] << ", density_fft = " << density_fft[i] << std::endl;
  //     error->all(FLERR, "PPPM_MAZE: Smooth kernel application failed, work2 differs from work1");
  //     break;
  //   }
  //   if (std::abs(work2[2*i + 1]) > 1e-9) {
  //     std::cout << "PPPM_MAZE: Smooth kernel application failed at index " << i << ": imaginary part = "
  //       << work2[2*i + 1] << std::endl;
  //     error->all(FLERR, "PPPM_MAZE: Smooth kernel application failed, work2 has non-zero imaginary part");
  //     break;
  //   }
  // }
  // // if (flag) {
  // //   error->all(FLERR, "PPPM_MAZE: Smooth kernel application failed, work2 differs from work1");
  // // }


  // Bring density values back to 3d brick
  n = 0;
  for (int iz = nzlo_in; iz <= nzhi_in; ++iz) {
    for (int iy = nylo_in; iy <= nyhi_in; ++iy) {
      for (int ix = nxlo_in; ix <= nxhi_in; ++ix) {
        // std::cout << "Setting density_brick at (" << ix << ", " << iy << ", " << iz << ") from work2[" << n << "]" << std::endl;
        // double correct = density_brick[iz][iy][ix];
        // if (std::abs(work2[n] - correct) > 1e-7) {
        //   std::cout << "PPPM_MAZE: Smooth kernel application failed at index (" << ix << ", " << iy << ", " << iz << "): work2 = "
        //     << work2[n] << ", density_brick = " << correct << std::endl;
        //   error->all(FLERR, "PPPM_MAZE: Smooth kernel application failed, work2 differs from density_brick");
        // }
        density_brick[iz][iy][ix] = work2[n];
        // density_brick[iz][iy][ix] = -100;
        n += 2; // Skip imaginary part
      }
    }
  }

  // additional operations for PPPM_MAZE if needed
  std::cout << "PPPM_MAZE: make_rho complete." << std::endl;
}

void PPPM_MAZE::set_smooth_kernel_wedland()
{
  if (smooth_kernel) {
    return;
  }
  memory->create(smooth_kernel, 2*nfft, "pppm_maze:smooth_kernel");

  bigint ngridtotal = (bigint) nx_pppm * ny_pppm * nz_pppm;
  double scaleinv = 1.0/ngridtotal;

  boxlo = domain->boxlo;

  memset(&(density_brick[nzlo_out][nylo_out][nxlo_out]),0,
         ngrid*sizeof(FFT_SCALAR));

  double sigma = smooth_sigma * delxinv; // smoothing width in real space, can be adjusted
  double sigma2 = sigma * sigma;
  double alpha = 1.0 / (2.0 * sigma2); // smoothing parameter for Gaussian kernel

  std::cout << "PPPM_MAZE: Setting smooth kernel wedland = " << sigma << ", alpha = " << alpha << std::endl;

  // Set a gaussian smooth kernel for P3M smoothing
  for (int k = nzlo_in; k <= nzhi_in; ++k) {
    int kk = wrap(k, nz_pppm);
    double dk = boxlo[2] + (kk + 0.0) * delzinv; // center of the grid cell in z
    for (int j = nylo_in; j <= nyhi_in; ++j) {
      int jj = wrap(j, ny_pppm);
      double dj = boxlo[1] + (jj + 0.0) * delyinv; // center of the grid cell in y
      for (int i = nxlo_in; i <= nxhi_in; ++i) {
        int ii = wrap(i, nx_pppm);
        double di = boxlo[0] + (ii + 0.0) * delxinv; // center of the grid cell in x
        // std::cout << "Setting smooth kernel at (" << i << ", " << j << ", " << k << ")" << std::endl;
        double dr2 = di * di + dj * dj + dk * dk;
        // alpha = 1 / (2 * sigma^2),  sigma = smoothing_sigma / delxinv (assuming uniform grid spacing)
        // alpha = 800.5; // smoothing parameter, can be adjusted
        
        // density_brick[k][j][i] = std::pow(1.0 - t, 4) * (4.0*t + 1);
      }
    }
  }

  // gc->reverse_comm(Grid3d::KSPACE,this,REVERSE_RHO,1,sizeof(FFT_SCALAR),
  //                  gc_buf1,gc_buf2,MPI_FFT_SCALAR);
  brick2fft();

  // Do FFTs
  int n;

  // Transform gaussian smooth kernel to Fourier space
  n = 0;
  for (int i = 0; i < nfft; i++) {
    work1[n++] = density_fft[i];
    work1[n++] = ZEROF;
  }

  fft1->compute(work1,work1,FFT3d::FORWARD);

  // Store smooth kernel in Fourier space in smooth_kernel array
  // std::memcpy(smooth_kernel, work1, 2 * nfft_both * sizeof(FFT_SCALAR));
  for (int i = 0; i < 2*nfft; ++i) {
    smooth_kernel[i] = work1[i] * scaleinv;  // Normalize by total number of grid points
  }
  // for (int i = 0; i < nfft; ++i) {
  //   smooth_kernel[2*i] = scaleinv;   // Test with uniform kernel
  //   smooth_kernel[2*i + 1] = ZEROF;  // Test with uniform kernel
  // }
  write_smooth_kernel_vtk();
}

void PPPM_MAZE::smooth_rho() {
  if (do_smooth) {
    smooth_rho_gauss();
  }
}

void PPPM_MAZE::lcg_set(double ***x, double val) {
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        x[k][j][i] = val;
      }
    }
  }
}

void PPPM_MAZE::lcg_copy(double*** src, double*** dst) {
  // std::cout << "PPPM_MAZE: Copying data from src " << src << " to dst " << dst << std::endl << std::flush;
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        dst[k][j][i] = src[k][j][i];
      }
    }
  }
}

void PPPM_MAZE::lcg_check_nan(double ***x, const char *array_name)
{
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        if (std::isnan(x[k][j][i])) {
          error->all(FLERR, "PPPM_MAZE: Found NaN in array " + std::string(array_name) + " at index (" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")");
        }
      }
    }
  }
}

/* z = alpha * x + y */
void PPPM_MAZE::lcg_daxpy(double alpha, double*** x, double*** y, double*** z)
{
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        z[k][j][i] = alpha * x[k][j][i] + y[k][j][i];
      }
    }
  }
}

/* z = alpha * x */
void PPPM_MAZE::lcg_dscal(double alpha, double*** x)
{
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        x[k][j][i] *= alpha;
      }
    }
  }
}

/** z = <x, y> */
double PPPM_MAZE::lcg_ddot(double*** x, double*** y)
{
  double sum = 0.0;
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        sum += x[k][j][i] * y[k][j][i];
      }
    }
  }

  double global_sum = 0.0;
  MPI_Allreduce(&sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, world);

  return global_sum;
}

/** z = ||x||_inf */
double PPPM_MAZE::lcg_norm_inf(double*** x)
{
  double max = 0.0;
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        if (std::abs(x[k][j][i]) > max) {
          max = std::abs(x[k][j][i]);
        }
      }
    }
  }

  double global_max = 0.0;
  MPI_Allreduce(&max, &global_max, 1, MPI_DOUBLE, MPI_MAX, world);
  // MPI_Allreduce(&max, &max, 1, MPI_DOUBLE, MPI_MAX, world);

  return global_max;
}

void PPPM_MAZE::print222(double*** x, const char* name) {
  std::cout << "Printing " << name << ":" << std::endl;
  for (int k = -1; k <= 1; ++k) {
    for (int j = -1; j <= 1; ++j) {
      // int i = 0;
      for (int i = -1; i <= 1; ++i) {
        std::cout << "| " << name << "[" << k << "][" << j << "][" << i << "] = " << x[k][j][i] << std::endl;
      }
    }
  }
}

/* dst = A . src  where A is the Laplace operator */
void PPPM_MAZE::laplace_filter(double ***src, double ***dst) {
  int i, j, k;

  double **km1, **kp1;
  double *jm1, *jp1;

  // Copy src to laplace_tmp as the array that allows for ghost cell communication
  if ( src != laplace_tmp ) {
    lcg_copy(src, laplace_tmp);
  }
  gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_LAPLACE,1,sizeof(double),
                     gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);

  // // Test 20 real laplace filter to see that it is doing what i want it to
  // for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
  //   for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
  //     for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
  //       laplace_tmp[k][j][i] = 0.0;
  //     }
  //   }
  // }
  // laplace_tmp[0][0][0] = 100.0;
  // gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_LAPLACE,1,sizeof(double),
  //                   gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);

  // print222(laplace_tmp, "laplace_tmp before iterations");
  // for (int iter=0; iter<20; ++iter) {
  //   for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
  //     km1 = laplace_tmp[k-1];
  //     kp1 = laplace_tmp[k+1];
  //     for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
  //       jm1 = laplace_tmp[k][j-1];
  //       jp1 = laplace_tmp[k][j+1];
  //       for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
  //         dst[k][j][i] = 
  //           laplace_tmp[k][j][i-1] + laplace_tmp[k][j][i+1] \
  //             + km1[j][i] + kp1[j][i] \
  //             + jm1[i] + jp1[i] \
  //             - 6.0 * laplace_tmp[k][j][i];
  //       }
  //     }
  //   }
  //   lcg_copy(dst, laplace_tmp);
  //   gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_LAPLACE,1,sizeof(double),
  //                     gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);
  //   print222(laplace_tmp, ("laplace_tmp after iteration " + std::to_string(iter+1)).c_str());
  // }
  // error->all(FLERR, "PPPM_MAZE: Laplace filter test complete. Exiting.");

  // std::cout << "PPPM_MAZE: Applying Laplace filter to " << src << " and storing result in " << dst << std::endl
  //   << "nxlo_lcg_in = " << nxlo_lcg_in << ", nxhi_lcg_in = " << nxhi_lcg_in << std::endl
  //   << "nylo_lcg_in = " << nylo_lcg_in << ", nyhi_lcg_in = " << nyhi_lcg_in << std::endl
  //   << "nzlo_lcg_in = " << nzlo_lcg_in << ", nzhi_lcg_in = " << nzhi_lcg_in << std::endl
  //   << "------------------------------------------" << std::endl
  //   << "nzlo_lcg_out = " << nzlo_lcg_out << ", nzhi_lcg_out = " << nzhi_lcg_out << std::endl
  //   << "nylo_lcg_out = " << nylo_lcg_out << ", nyhi_lcg_out = " << nyhi_lcg_out << std::endl
  //   << "nxlo_lcg_out = " << nxlo_lcg_out << ", nxhi_lcg_out = " << nxhi_lcg_out << std::endl
  //   << "------------------------------------------" << std::endl;
  for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    // std::cout << "Processing slice k = " << k << std::endl << std::flush;
    km1 = laplace_tmp[k-1];
    kp1 = laplace_tmp[k+1];
    for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      // std::cout << "  Processing row j = " << j << std::endl << std::flush;
      jm1 = laplace_tmp[k][j-1];
      jp1 = laplace_tmp[k][j+1];
      for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        // std::cout << "    Processing column i = " << i << std::endl << std::flush;
        dst[k][j][i] = 
          laplace_tmp[k][j][i-1] + laplace_tmp[k][j][i+1] \
            + km1[j][i] + kp1[j][i] \
            + jm1[i] + jp1[i] \
            - 6.0 * laplace_tmp[k][j][i];
      }
    }
  }
  // lcg_dscal(delxinv * delxinv, dst); // Scale by 1/h^2 for the Laplace operator
  // std::cout << "PPPM_MAZE: Laplace filter applied." << std::endl;
}

void PPPM_MAZE::verlet_update()
{
  double app;
  // double **ptr1, *ptr2;
  for (int iz=nzlo_lcg_in; iz<=nzhi_lcg_in; ++iz) {
    for (int iy=nylo_lcg_in; iy<=nyhi_lcg_in; ++iy) {
      for (int ix=nxlo_lcg_in; ix<=nxhi_lcg_in; ++ix) {
        app = curr_phi[iz][iy][ix];
        curr_phi[iz][iy][ix] = 2.0 * app - prev_phi[iz][iy][ix];
        prev_phi[iz][iy][ix] = app;
      }
    }
  }
}

int PPPM_MAZE::conj_grad(double ***b, double ***x0, double ***x, double tol) {
  // Implement the conjugate gradient method to solve Ax = b
  // where A is the Laplace operator, x0 is the initial guess, and tol is the tolerance for convergence

  long int n = nx_pppm;
  long int n2 = n * n;
  // long int size = nx_pppm * ny_pppm * nz_pppm; // Total number of grid points
  long int max_iter = std::min(n2, static_cast<long int>(LCG_MAX_ITER));
  int iter = 0, res = -1;
  double alpha, beta, r_dot_v, rn_dot_rn, rn_dot_vn;

  // Allow for inplace computation by having b == x
  laplace_filter(x0, r);  // r = A . x
  // r = A . x - b
  lcg_daxpy(-1.0, b, r, r);  // r = A . x - b

  // std::cout << "PPPM_MAZE: LCG y, x, x0 " << y << ", " << x << ", " << x0 << std::endl << std::flush; 
  // std::cout << "PPPM_MAZE: LCG r2_norm before = " << lcg_ddot(r, r) << std::endl << std::flush;
  
  if (x != x0) {
    std::cout << "PPPM_MAZE: Copying initial guess x0 to x" << std::endl << std::flush;
    lcg_copy(x0, x);
  }

  // lcg_check_nan(r, "r after initial residual computation");
  
  // p = -v = -(P^-1 . r) = - ( -r / 6.0 ) = r / 6.0
  lcg_copy(r, p);  // p = r
  lcg_dscal(1.0 / 6.0, p);  // p = r / 6.0
  
  // Since v = P^-1 . r = -r / 6.0 we do not need to ever compute v
  // We can also remove 2 dot products per iteration by computing
  //   r_dot_v and rn_dot_vn directly from the previous values
  r_dot_v = - lcg_ddot(r, p);  // <r, v>

  // std::cout << "PPPM_MAZE: LCG r_dot_v = " << r_dot_v << std::endl << std::flush;

  double min_r2 = 1e20;
  double min_rinf = 1e20;
  
  while (iter < max_iter) {
    // std::cout << "CHECK 5 1 " << std::endl << std::flush;
    laplace_filter(p, Ap);  // Ap = A . p
    
    // std::cout << "CHECK 5 2 " << std::endl << std::flush;
    double p_dot_Ap = lcg_ddot(p, Ap);  // <p | A | p>
    alpha = r_dot_v / p_dot_Ap;  // alpha = <r, v> / <p | A | p>
    // alpha = r_dot_v / lcg_ddot(p, Ap);  // alpha = <r, v> / <p | A | p>
    
    lcg_daxpy(alpha, p, x, x);  // x_new = x + alpha * p
    lcg_daxpy(alpha, Ap, r, r);  // r_new = r + alpha * Ap
    
    rn_dot_rn = lcg_ddot(r, r);
    if (rn_dot_rn < min_r2) {
      min_r2 = rn_dot_rn;
    }
    if (lcg_norm_inf(r) < min_rinf) {
      min_rinf = lcg_norm_inf(r);
    }
    // std::cout << "PPPM_MAZE: LCG r2_norm[" << iter << "] = " << rn_dot_rn 
    //   << ", p_dot_Ap = " << p_dot_Ap
    //   << ", alpha = " << alpha
    //   << ", r_dot_v = " << r_dot_v
    //   << ", beta = " << beta
    //   << std::endl << std::flush;
    if (lcg_norm_inf(r) <= tol) {
      res = iter;
      break;
    }

    rn_dot_vn = - rn_dot_rn / 6.0;  // <r_new, v_new> = - <r_new, r_new> / 6.0
    beta = rn_dot_vn / r_dot_v;  // beta = <r_new, v_new> / <r, v>
    r_dot_v = rn_dot_vn;

    lcg_dscal(beta, p);  // p_new = beta * p
    lcg_daxpy(1.0 / 6.0, r, p, p);  // p = p - v = p + r / 6.0

    // lcg_check_nan(x, ("x after iteration " + std::to_string(iter)).c_str());

    iter++;
  }

  if (res == -1) {
    std::cout << "PPPM_MAZE: Conjugate gradient did not converge within " << max_iter << " iterations." << std::endl;
    std::cout << "PPPM_MAZE: Minimum residual norm achieved: " << min_r2 << std::endl;
    std::cout << "PPPM_MAZE: Minimum infinity norm of residual achieved: " << min_rinf << std::endl;
  } else {
    std::cout << "PPPM_MAZE: Conjugate gradient converged in " << res << " iterations." << std::endl;
  }

  return res;  // Return the number of iterations taken to converge
}

int PPPM_MAZE::verlet_poisson()
{
  // int i, j, k;
  int iter_conv;
  double h = 1.0 / delxinv; // Assuming uniform grid spacing in all directions
  // Update previous and current electric fields using Verlet integration

  if (delxinv != delyinv || delxinv != delzinv) {
    error->all(FLERR, "PPPM_MAZE: Non-uniform grid spacing is not supported in verlet_poisson");
  }

  // lcg_set(lcg_brick_tmp, 1.0); // Initialize temporary brick to zero

  // double test_norm = lcg_ddot(curr_phi, curr_phi) / ngrid;
  // std::cout << "PPPM_MAZE: Norm of updated electric potential = " << test_norm 
  //   << std::endl
  //   << "  Potential at 0 0 0 = " << curr_phi[0][0][0]
  //   // << std::endl
  //   // << "  Density at   0 0 0 = " << density_brick[0][0][0]
  //   // << " q_tot: " << lcg_ddot(density_brick, lcg_brick_tmp) / delvolinv
  //   << std::endl;

  // std::cout << "PPPM_MAZE: Performing Verlet update on electric field..." << std::endl;
  verlet_update();
  
  // std::cout << "PPPM_MAZE: Applying Laplace filter to current electric field..." << std::endl;
  // Apply Laplace filter to current electric field
  // lcg_copy(curr_phi, lcg_brick_in);
  laplace_filter(curr_phi, lcg_brick_tmp);
  // std::cout << "PPPM_MAZE: Laplace filter applied to current electric field." << std::endl;
  // std::cout << "PPPM_MAZE: 4 * M_PI * delxinv = " << 4 * M_PI * delxinv << std::endl;
  // std::cout << "PPPM_MAZE: delxinv = " << delxinv << std::endl;
  // lcg_daxpy(4 * M_PI * delxinv, density_brick, lcg_brick_tmp, lcg_brick_tmp);
  lcg_daxpy(4 * M_PI * h * h, density_brick, lcg_brick_tmp, lcg_brick_tmp);
  // lcg_dscal(h*h, lcg_brick_tmp); // Scale by h^2 for the Laplace operator

  // lcg_check_nan(lcg_brick_tmp, "lcg_brick_tmp");

  // check that no 

  // double ***tmp;
  // memory->create(tmp, nzhi_lcg_in-nzlo_lcg_in+1, nyhi_lcg_in-nylo_lcg_in+1, nxhi_lcg_in-nxlo_lcg_in+1, "pppm_maze:tmp");

  // std::cout << "PPPM_MAZE: Adding source term to Laplace filter result..." << std::endl;
  // sigma_p = A . phi + 4 * pi * rho / eps
  // for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
  //   for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
  //     for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
  //       lcg_brick_tmp[k][j][i] += 4.0 * M_PI * density_brick[k][j][i] * delxinv;
  //     }
  //   }
  // }

  // std::cout << "PPPM_MAZE: Solving Poisson equation using conjugate gradient method..." << std::endl;
  // lcg_check_nan(lcg_brick_tmp, "lcg_brick_tmp before");
  // lcg_check_nan(y, "y before");
  iter_conv = conj_grad(lcg_brick_tmp, y, y, lcg_tol);
  // std::cout << "PPPM_MAZE: Conjugate gradient converged in " << iter_conv << " iterations." << std::endl;
  // lcg_check_nan(y, "y after");

  if (iter_conv < 0) {
    error->all(FLERR, "PPPM_MAZE: Conjugate gradient did not converge");
  }

  // std::cout << "PPPM_MAZE: Conjugate gradient converged in " << iter_conv << " iterations." << std::endl;
  // std::cout << "PPPM_MAZE: Updating current electric field with solution from conjugate gradient..." << std::endl;
  // for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
  //   for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
  //     for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
  //       curr_phi[k][j][i] -= y[k][j][i];
  //     }
  //   }
  // }
  // lcg_check_nan(curr_phi, "curr_phi");
  lcg_daxpy(-1.0, y, curr_phi, curr_phi); // curr_phi = curr_phi - y

  return iter_conv; // Return number of iterations for convergence
}

void PPPM_MAZE::fieldforce()
{
  if (do_pppm_compute) {
    PPPM::fieldforce();
    return;
  }
  int i, l, m, n, nx, ny, nz, mx, my, mz;
  double dx, dy, dz;
  double x0, y0, z0;
  double ekx, eky, ekz;
  double *q = atom->q;
  double **x = atom->x;
  double **f = atom->f;

  int nlocal = atom->nlocal;

  double ***phi = curr_phi;
  double vdx, vdy, vdz;

  // std::cout << "CHECK 1" << std::endl << std::flush;
  
  gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_FIELD,1,sizeof(double),
  gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);
  
  // std::cout << "CHECK 2" << std::endl << std::flush;
  // TODO: Add force computation and energy calculation
  for (i = 0; i < nlocal; i++) {
    nx = part2grid[i][0];
    ny = part2grid[i][1];
    nz = part2grid[i][2];
    dx = nx+shiftone - (x[i][0]-boxlo[0])*delxinv;
    dy = ny+shiftone - (x[i][1]-boxlo[1])*delyinv;
    dz = nz+shiftone - (x[i][2]-boxlo[2])*delzinv;
    
    compute_rho1d(dx,dy,dz);
    
    ekx = eky = ekz = 0.0;
    // std::cout << "CHECK 3 4 force[" << i << "] before loop " << f[i][0] << " " << f[i][1] << " " << f[i][2] << std::endl << std::flush;
    for (n = nlower; n <= nupper; n++) {
      mz = n + nz;
      // if (mz < nzlo_lcg_in || mz > nzhi_lcg_in) continue;
      // if (mz == nzlo_lcg_out || mz == nzhi_lcg_out) continue;
      z0 = rho1d[2][n];
      for (m = nlower; m <= nupper; m++) {
        my = m + ny;
        // if (my < nylo_lcg_in || my > nyhi_lcg_in) continue;
        // if (my == nylo_lcg_out || my == nyhi_lcg_out) continue;
        y0 = z0 * rho1d[1][m];
        for (l = nlower; l <= nupper; l++) {
          mx = l + nx;
          // if (mx < nxlo_lcg_in || mx > nxhi_lcg_in) continue;
          // if (mx == nxlo_lcg_out || mx == nxhi_lcg_out) continue;
          x0 = y0 * rho1d[0][l];
          
          // std::cout << "CHECK 3 5 " << mx << " " << my << " " << mz << std::endl << std::flush;
          // std::cout << "          " << x0 << " " << y0 << " " << z0 << std::endl << std::flush;
          
          
          // std::cout << "CHECK 3 6 " << mx << " " << my << " " << mz << std::endl << std::flush;
          // std::cout << "  phi_x+1  phi_x-1 " << phi[mz][my][mx+1] << "  " << phi[mz][my][mx-1] << std::endl << std::flush;
          vdx = (phi[mz][my][mx+1] - phi[mz][my][mx-1]) * 0.5 * delxinv;
          vdy = (phi[mz][my+1][mx] - phi[mz][my-1][mx]) * 0.5 * delyinv;
          vdz = (phi[mz+1][my][mx] - phi[mz-1][my][mx]) * 0.5 * delzinv;
          // std::cout << "CHECK 3 10 vdx: " << vdx << " vdy: " << vdy << " vdz: " << vdz << std::endl << std::flush;
          
          ekx -=  x0 * vdx;
          eky -=  x0 * vdy;
          ekz -=  x0 * vdz;
        }
      }
    }
    
    const double qfactor = qqrd2e * scale * q[i];
    f[i][0] += qfactor * ekx;
    f[i][1] += qfactor * eky;
    f[i][2] += qfactor * ekz;
    // std::cout << "CHECK 3 4 force[" << i << "] after loop " << f[i][0] << " " << f[i][1] << " " << f[i][2]
    //   << std::endl << std::endl << std::flush;
  }
}

void PPPM_MAZE::compute(int eflag, int vflag)
{
  if (do_pppm_compute) {
    PPPM::compute(eflag, vflag);
    return;
  }
  int iter_conv = 0;

  if (atom->natoms != natoms_original) {
    qsum_qsq();
    natoms_original = atom->natoms;
  }

  // return if there are no charges

  if (qsqsum == 0.0) return;

  if (atom->nmax > nmax) {
    memory->destroy(part2grid);
    nmax = atom->nmax;
    memory->create(part2grid,nmax,3,"pppm:part2grid");
  }
  
  // find grid points for all my particles
  // map my particle charge onto my local 3d density grid
  particle_map();
  make_rho();
  smooth_rho();

  // Compute the electric field using the Verlet method
  iter_conv = verlet_poisson();

  // calculate the force on my particles
  // phi_to_field();
  fieldforce();
  
  // std::cout << "PPPM_MAZE: Convergence achieved in " << iter_conv << " iterations." << std::endl;
}

void PPPM_MAZE::pack_forward_grid(int which, void *vbuf, int nlist, int *list)
{
  auto *buf = (double *) vbuf;
  double *src;

  // std::cout << "PPPM_MAZE: Packing forward grid for which = " << which << ", nlist = " << nlist << std::endl;
  
  if (which == FORWARD_LAPLACE) {
    src = &laplace_tmp[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
  } else if (which == FORWARD_FIELD) {
    src = &curr_phi[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
  } else {
    error->all(FLERR, "PPPM_MAZE: Unknown pack_forward_grid type");
  }
  // src = &T_electron[nzlo_out][nylo_out][nxlo_out];

  for (int i = 0; i < nlist; i++) buf[i] = src[list[i]];
}

/* ----------------------------------------------------------------------
   unpack another proc's own values from buf and set own ghost values
------------------------------------------------------------------------- */

void PPPM_MAZE::unpack_forward_grid(int which, void *vbuf, int nlist, int *list)
{
  auto *buf = (double *) vbuf;
  double *dest;

  // std::cout << "PPPM_MAZE: unpack_forward_grid called with which = " << which << ", nlist = " << nlist << std::endl;
  
  if (which == FORWARD_LAPLACE) {
    dest = &laplace_tmp[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
  } else if (which == FORWARD_FIELD) {
    dest = &curr_phi[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
  } else {
    error->all(FLERR, "PPPM_MAZE: Unknown unpack_forward_grid type");
  }

  for (int i = 0; i < nlist; i++) dest[list[i]] = buf[i];
}

//**********************************************************************************************************************

#include <fstream>
#include <string>

void PPPM_MAZE::write_smooth_kernel_vtk()
{
  const int ni = nxhi_in - nxlo_in + 1;
  const int nj = nyhi_in - nylo_in + 1;
  const int nk = nzhi_in - nzlo_in + 1;

  const double dx = 1.0 / delxinv;
  const double dy = 1.0 / delyinv;
  const double dz = 1.0 / delzinv;

  const std::string filename =
      "smooth_kernel.vtk";

  std::ofstream out(filename);
  if (!out) error->one(FLERR, "Could not open VTK output file");

  std::cout << "Writing smooth kernel to " << filename << std::endl;
  std::cout << "Grid dimensions: " << ni << " x " << nj << " x " << nk << std::endl;
  std::cout << "Grid spacing: dx = " << dx << ", dy = " << dy << ", dz = " << dz << std::endl;
  std::cout << "Box origin: (" << boxlo[0] << ", " << boxlo[1] << ", " << boxlo[2] << ")" << std::endl;
  std::cout << "Grid bounds: x = [" << nxlo_in << ", " << nxhi_in << "], y = [" << nylo_in << ", " << nyhi_in
            << "], z = [" << nzlo_in << ", " << nzhi_in << "]" << std::endl;

  out << "# vtk DataFile Version 3.0\n"
      << "PPPM_MAZE smooth kernel\n"
      << "ASCII\n"
      << "DATASET STRUCTURED_POINTS\n"
      << "DIMENSIONS " << ni << ' ' << nj << ' ' << nk << '\n'
      << "ORIGIN "
      << boxlo[0] + nxlo_in * dx << ' '
      << boxlo[1] + nylo_in * dy << ' '
      << boxlo[2] + nzlo_in * dz << '\n'
      << "SPACING " << dx << ' ' << dy << ' ' << dz << '\n'
      << "POINT_DATA " << ni * nj * nk << '\n'
      << "SCALARS smooth_kernel double 1\n"
      << "LOOKUP_TABLE default\n";

  // VTK ordering: x varies fastest, then y, then z.
  for (int k = nzlo_in; k <= nzhi_in; ++k)
    for (int j = nylo_in; j <= nyhi_in; ++j)
      for (int i = nxlo_in; i <= nxhi_in; ++i)
        out << density_brick[k][j][i] << '\n';
}
