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
#include "pair_wedland.h"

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

#define brick_MAX_ITER 100000

int wrap(int i, int n) {
  return i > n / 2 ? i - n : i;
}

PPPM_MAZE::PPPM_MAZE(LAMMPS *lmp) : PPPM(lmp), 
  gc_lcg(nullptr), gc_lcg_buf1(nullptr), gc_lcg_buf2(nullptr),
  laplace_tmp(nullptr),
  brick_tmp(nullptr),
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

  if (std::strcmp(smooth_type, "wedland") == 0 && dynamic_cast<PairLJCutWedland*>(force->pair) == nullptr) {
    // std::cout << "PPPM_MAZE: Pair style is LJ/Cut/wedland" << std::endl;
    error->all(FLERR, "PPPM_MAZE: Pair style must be lj/cut/wedland when using smooth_type=wedland");
  // } else {
  //   std::cout << "PPPM_MAZE: Pair style is not LJ/Cut/wedland" << std::endl;
  }
}

void PPPM_MAZE::settings(int narg, char **arg)
{
  if (narg < 1)
    utils::missing_cmd_args(FLERR, fmt::format("kspace_style {}", force->kspace_style), error);

  accuracy_relative = fabs(utils::numeric(FLERR,arg[0],false,lmp));
  if (accuracy_relative > 1.0)
    error->all(FLERR, 1, "Invalid relative accuracy {:g} for kspace_style {}",
               accuracy_relative, force->kspace_style);

  int cnt_arg = 1;
  if (narg > cnt_arg) {
    lcg_tol = fabs(utils::numeric(FLERR,arg[cnt_arg],false,lmp));
  } else {
    lcg_tol = 1.0e-1; // default value
  }

  cnt_arg++;
  if (narg > cnt_arg) {
    smooth_sigma = fabs(utils::numeric(FLERR,arg[cnt_arg],false,lmp));
  } else {
    smooth_sigma = 1.0; // default value
  }

  cnt_arg++;
  if (narg > cnt_arg) {
    do_smooth = utils::numeric(FLERR,arg[cnt_arg],false,lmp);
  } else {
    do_smooth = 0; // default value
  }

  cnt_arg++;
  if (narg > cnt_arg) {
    n_lcg = utils::numeric(FLERR,arg[cnt_arg],false,lmp);
  } else {
    n_lcg = -1; // default value
  }

  cnt_arg++;
  if (narg > cnt_arg) {
    smooth_type = strdup(arg[cnt_arg]);
  } else {
    smooth_type = "gauss"; // default value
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
  //   brick_brick_in, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
  //   "pppm_maze:brick_brick_in"
  // );
  memory->create3d_offset(
    brick_tmp, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:brick_tmp"
  );
  memory->create3d_offset(
    laplace_tmp, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:laplace_tmp"
  );
  memory->create3d_offset(
    y, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:y"
  );

  brick_set(y, 0.0); // Set all elements of y to zero
  brick_set(prev_phi, 0.0); // Set all elements of prev_phi to zero
  brick_set(curr_phi, 0.0); // Set all elements of curr_phi to zero

  memory->create3d_offset(r, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:r");
  memory->create3d_offset(p, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:p");
  memory->create3d_offset(Ap, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:Ap");

  memory->create(smooth_kernel, 2*nfft_both, "pppm_maze:smooth_kernel");

  std::cout << "----------------------------------------" << std::endl;
  std::cout << "PPPM_MAZE: settings - accuracy_relative: " << accuracy_relative
            << ", lcg_tol: " << lcg_tol
            << ", smooth_sigma: " << smooth_sigma << std::endl
            << ", do_smooth: " << do_smooth << std::endl
            << ", n_lcg: " << n_lcg << std::endl
            << ", smooth_type: " << smooth_type << std::endl
            << ", pair_style: " << typeid(force->pair).name()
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
  
  memory->destroy3d_offset(brick_tmp, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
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

  set_smooth_kernel(); // Set the smooth kernel for charge distribution smoothing
  write_smooth_kernel_vtk(); // Write the smooth kernel to a VTK file for visualization

  // additional setup for PPPM_MAZE if needed
  std::cout << "PPPM_MAZE: Setup complete." << std::endl;
}

void PPPM_MAZE::make_rho()
{
  // call base class make_rho
  PPPM::make_rho();

  gc->reverse_comm(Grid3d::KSPACE,this,REVERSE_RHO,1,sizeof(FFT_SCALAR),
    gc_buf1,gc_buf2,MPI_FFT_SCALAR);
}

/*
Allocate and initialize the Gaussian smoothing kernel in Fourier space.
The kernel is generated in real space as a 3D Gaussian function, normalized, and then transformed
to Fourier space using the forward FFT.
The resulting Fourier-space kernel is stored in the grid structure for later use in smoothing the charge distribution.
*/
void PPPM_MAZE::set_smooth_kernel_gauss()
{
  bigint ngridtotal = (bigint) nx_pppm * ny_pppm * nz_pppm;
  double scaleinv = 1.0/ngridtotal;

  boxlo = domain->boxlo;

  memset(&(density_brick[nzlo_out][nylo_out][nxlo_out]),0,
         ngrid*sizeof(FFT_SCALAR));

  double sigma_grid, alpha;
  sigma = 1 / (g_ewald * std::sqrt(2.0));  // Compute sigma based on the g_ewal calculated by PPPM
  sigma_grid = sigma * delxinv;  // Bring sigma into grid units
  alpha = 1.0 / (2.0 * sigma_grid * sigma_grid); // smoothing parameter for Gaussian kernel

  std::cout << "PPPM_MAZE: Setting smooth kernel with sigma = " << sigma << ", alpha = " << alpha << std::endl;

  // Set a gaussian smooth kernel for P3M smoothing
  double norm = 0.0;
  double app;
  for (int k = nzlo_in; k <= nzhi_in; ++k) {
    int kk = wrap(k, nz_pppm);
    // double dk = boxlo[2] + (kk + 0.0);
    double dk = kk;
    for (int j = nylo_in; j <= nyhi_in; ++j) {
      int jj = wrap(j, ny_pppm);
      // double dj = boxlo[1] + (jj + 0.0);
      double dj = jj;
      for (int i = nxlo_in; i <= nxhi_in; ++i) {
        int ii = wrap(i, nx_pppm);
        // double di = boxlo[0] + (ii + 0.0);
        double di = ii;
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
  brick_dscal(scaleinv / norm, density_brick); // Normalize the smooth kernel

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

/*
Allocate and initialize the Wendland C2 smoothing kernel in Fourier space.
The kernel is the normalized Wendland C2 screening density (compact support r <= sigma):
    rho(r) propto (1 - r/sigma)^4 * (4*r/sigma + 1), for r <= sigma, 0 otherwise.
It is generated in real space, normalized discretely (as done for the Gaussian kernel) and then
transformed to Fourier space using the forward FFT.
*/
void PPPM_MAZE::set_smooth_kernel_wedland()
{
  bigint ngridtotal = (bigint) nx_pppm * ny_pppm * nz_pppm;
  double scaleinv = 1.0/ngridtotal;

  boxlo = domain->boxlo;

  memset(&(density_brick[nzlo_out][nylo_out][nxlo_out]),0,
         ngrid*sizeof(FFT_SCALAR));

  sigma = cutoff;  // Use the cutoff distance as the smoothing width
  double sigma_grid = sigma * delxinv; // smoothing width in real space, can be adjusted
  double r, t;

  std::cout << "PPPM_MAZE: Setting smooth kernel wedland = " << sigma_grid << ", alpha = " << alpha << std::endl;

  // Set a Wendland C2 smooth kernel for P3M smoothing
  double norm = 0.0;
  double app;
  for (int k = nzlo_in; k <= nzhi_in; ++k) {
    int kk = wrap(k, nz_pppm);
    double dk = kk;
    for (int j = nylo_in; j <= nyhi_in; ++j) {
      int jj = wrap(j, ny_pppm);
      double dj = jj;
      for (int i = nxlo_in; i <= nxhi_in; ++i) {
        int ii = wrap(i, nx_pppm);
        double di = ii;
        double dr2 = di * di + dj * dj + dk * dk;
        r = sqrt(dr2);
        if (r <= sigma_grid) {
          t = r / sigma_grid;
          app = pow(1.0 - t, 4) * (4.0 * t + 1.0);  // Wendland C2 kernel
        } else {
          app = 0.0;
        }
        density_brick[k][j][i] = app;
        norm += app;
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, &norm, 1, MPI_DOUBLE, MPI_SUM, world);
  std::cout << "PPPM_MAZE: Normalizing smooth kernel with total sum = " << norm << std::endl;
  brick_dscal(scaleinv / norm, density_brick); // Normalize the smooth kernel

  brick2fft();

  int n;
  // Transform Wendland C2 smooth kernel to Fourier space
  n = 0;
  for (int i = 0; i < nfft; i++) {
    work1[n++] = density_fft[i];
    work1[n++] = ZEROF;
  }
  fft1->compute(work1,work1,FFT3d::FORWARD);

  // Store smooth kernel in Fourier space in smooth_kernel array
  for (int i = 0; i < 2*nfft; ++i) {
    smooth_kernel[i] = work1[i];  // Normalize by total number of grid points
  }
}

/*
Apply the selected smooth kernel to the charge density in Fourier space.
*/
void PPPM_MAZE::set_smooth_kernel() {
  if (do_smooth) {
    if (std::strcmp(smooth_type, "gauss") == 0) {
      std:cout << "PPPM_MAZE: Using Gaussian smooth kernel" << std::endl;
      set_smooth_kernel_gauss();
    } else if (std::strcmp(smooth_type, "wedland") == 0) {
      std::cout << "PPPM_MAZE: Using Wendland smooth kernel" << std::endl;
      set_smooth_kernel_wedland();
    } else {
      error->all(FLERR, std::string("PPPM_MAZE: Unknown smooth kernel type: ") + smooth_type);
    }
  }
}

/*
Smooth the charge density in Fourier space by multiplying with the smooth kernel.
rho = FFT^{-1} ( smooth_kernel * FFT(rho) )
*/
void PPPM_MAZE::smooth_rho_fft()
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

void PPPM_MAZE::smooth_rho() {
  if (do_smooth) {
    smooth_rho_fft();
  }
}

/*
`x = val`

@param x: the 3-D array to be set
@param val: the value to set the array elements to
*/
void PPPM_MAZE::brick_set(double ***x, double val) {
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        x[k][j][i] = val;
      }
    }
  }
}

/*
`dst = src`

@param src: the source 3-D array
@param dst: the destination 3-D array where the data is copied to
*/
void PPPM_MAZE::brick_copy(double*** src, double*** dst) {
  // std::cout << "PPPM_MAZE: Copying data from src " << src << " to dst " << dst << std::endl << std::flush;
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        dst[k][j][i] = src[k][j][i];
      }
    }
  }
}

void PPPM_MAZE::brick_check_nan(double ***x, const char *array_name)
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

/*
`z = alpha * x + y`

@param alpha: the scalar multiplier
@param x: the first 3-D array
@param y: the second 3-D array
@param z: the destination 3-D array where the result is stored
*/
void PPPM_MAZE::brick_daxpy(double alpha, double*** x, double*** y, double*** z)
{
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        z[k][j][i] = alpha * x[k][j][i] + y[k][j][i];
      }
    }
  }
}

/*
`x = alpha * x`

@param alpha: the scalar multiplier
@param x: the 3-D array to be scaled
*/
void PPPM_MAZE::brick_dscal(double alpha, double*** x)
{
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        x[k][j][i] *= alpha;
      }
    }
  }
}

/*
`z = <x, y>`

@param x: the first 3-D array
@param y: the second 3-D array

@return the dot product of the two 3-D arrays
*/
double PPPM_MAZE::brick_ddot(double*** x, double*** y)
{
  double sum = 0.0;
  for (int k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (int j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (int i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        sum += x[k][j][i] * y[k][j][i];
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, world);

  return sum;
}

/* z = ||x||_inf */
double PPPM_MAZE::brick_norm_inf(double*** x)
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
  MPI_Allreduce(MPI_IN_PLACE, &max, 1, MPI_DOUBLE, MPI_MAX, world);

  return max;
}

/* 
Apply a 3-D Laplace filter to a 3-D array with cyclic boundary conditions. `dst = A . src`

@param src: the source 3-D array to which the Laplace filter is applied
@param dst: the destination 3-D array where the result of the Laplace filter is stored (can be the same as src)
*/
void PPPM_MAZE::laplace_filter(double ***src, double ***dst) {
  int i, j, k;

  double **km1, **kp1;
  double *jm1, *jp1;

  if ( src == laplace_tmp ) {
    error->all(FLERR, "PPPM_MAZE: laplace_filter called with src == laplace_tmp, which is not allowed.");
  }
  // Copy src to laplace_tmp as the array that allows for ghost cell communication
  brick_copy(src, laplace_tmp);
  gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_LAPLACE,1,sizeof(double),
                     gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);

  for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    km1 = laplace_tmp[k-1];
    kp1 = laplace_tmp[k+1];
    for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      jm1 = laplace_tmp[k][j-1];
      jp1 = laplace_tmp[k][j+1];
      for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        dst[k][j][i] = 
          laplace_tmp[k][j][i-1] + laplace_tmp[k][j][i+1] \
            + km1[j][i] + kp1[j][i] \
            + jm1[i] + jp1[i] \
            - 6.0 * laplace_tmp[k][j][i];
      }
    }
  }
}

/*
Update the potential field using the Verlet integration scheme. `phi_(t+1) = 2 * phi_t - phi_(t-1)`.
`curr_phi` is updated with the new potential values, and `prev_phi` is updated with the old potential
values for the next iteration.
*/
void PPPM_MAZE::verlet_update()
{
  double app;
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

/*
Solve the system of linear equations `A.x = b` using the conjugate gradient method where A is the Laplace filter
Allows in-place computation by having either `x == b` OR `x == x0`
@param b: the right-hand side of the system of equations
@param x0: the initial guess for the solution
@param x: the solution to the system of equations
@param tol: the tolerance for the solution

@return the number of iterations for convergence of the LCG
*/
int PPPM_MAZE::conj_grad(double ***b, double ***x0, double ***x, double tol) {
  long int n = nx_pppm;
  long int n2 = n * n;
  long int max_iter = std::min(n2, static_cast<long int>(brick_MAX_ITER));
  int iter = 0, res = -1;
  double alpha, beta, r_dot_v, rn_dot_rn, rn_dot_vn;

  // Allow for inplace computation by having b == x (use values in b before they are overwritten)
  laplace_filter(x0, r);  // r = A . x
  // r = A . x - b
  brick_daxpy(-1.0, b, r, r);  // r = A . x - b

  if (x != x0) {
    brick_copy(x0, x);
  }
  
  // p = -v = -(P^-1 . r) = - ( -r / 6.0 ) = r / 6.0
  brick_copy(r, p);  // p = r
  brick_dscal(1.0 / 6.0, p);  // p = r / 6.0
  
  // Since v = P^-1 . r = -r / 6.0 we do not need to ever compute v
  // We can also remove 2 dot products per iteration by computing
  //   r_dot_v and rn_dot_vn directly from the previous values
  r_dot_v = - brick_ddot(r, p);  // <r, v>

  // double min_r2 = 1e20;
  // double min_rinf = 1e20;
  
  while (iter < max_iter) {
    // std::cout << "CHECK 5 1 " << std::endl << std::flush;
    laplace_filter(p, Ap);  // Ap = A . p
    
    // std::cout << "CHECK 5 2 " << std::endl << std::flush;
    double p_dot_Ap = brick_ddot(p, Ap);  // <p | A | p>
    alpha = r_dot_v / p_dot_Ap;  // alpha = <r, v> / <p | A | p>
    // alpha = r_dot_v / brick_ddot(p, Ap);  // alpha = <r, v> / <p | A | p>
    
    brick_daxpy(alpha, p, x, x);  // x_new = x + alpha * p
    brick_daxpy(alpha, Ap, r, r);  // r_new = r + alpha * Ap
    
    rn_dot_rn = brick_ddot(r, r);
    // if (rn_dot_rn < min_r2) {
    //   min_r2 = rn_dot_rn;
    // }
    // if (brick_norm_inf(r) < min_rinf) {
    //   min_rinf = brick_norm_inf(r);
    // }
    // std::cout << "PPPM_MAZE: LCG r2_norm[" << iter << "] = " << rn_dot_rn 
    //   << ", p_dot_Ap = " << p_dot_Ap
    //   << ", alpha = " << alpha
    //   << ", r_dot_v = " << r_dot_v
    //   << ", beta = " << beta
    //   << std::endl << std::flush;
    if (brick_norm_inf(r) <= tol) {
      res = iter;
      break;
    }

    rn_dot_vn = - rn_dot_rn / 6.0;  // <r_new, v_new> = - <r_new, r_new> / 6.0
    beta = rn_dot_vn / r_dot_v;  // beta = <r_new, v_new> / <r, v>
    r_dot_v = rn_dot_vn;

    // p_new = beta * p_old - v_new = beta * p_old + r_new / 6.0
    brick_dscal(beta, p);  // p_new = beta * p
    brick_daxpy(1.0 / 6.0, r, p, p);  // p = p - v = p + r / 6.0

    iter++;
  }

  if (res == -1) {
    std::cout << "PPPM_MAZE: Conjugate gradient did not converge within " << max_iter << " iterations." << std::endl;
    // std::cout << "PPPM_MAZE: Minimum residual norm achieved: " << min_r2 << std::endl;
    // std::cout << "PPPM_MAZE: Minimum infinity norm of residual achieved: " << min_rinf << std::endl;
  } else {
    // std::cout << "PPPM_MAZE: Conjugate gradient converged in " << res << " iterations." << std::endl;
  }

  return res;  // Return the number of iterations taken to converge
}

/*
Apply Verlet algorithm to compute the updated value of the field phi, with LCG + SHAKE.
The previous `phi_prev` and current `curr_phi` fields and the `y` array are updated in place.

@return the number of iterations for convergence of the LCG
*/
int PPPM_MAZE::verlet_poisson()
{
  int iter_conv;
  double h = 1.0 / delxinv; // Assuming uniform grid spacing in all directions

  if (delxinv != delyinv || delxinv != delzinv) {
    error->all(FLERR, "PPPM_MAZE: Non-uniform grid spacing is not supported in verlet_poisson");
  }
  // phi_p_(k+1) = 2 * phi_k - phi_(k-1)
  verlet_update();
  
  // sigma_p = A . phi + 4 * pi * q / h = A . phi + 4 * pi * rho * h^2
  laplace_filter(curr_phi, brick_tmp);
  brick_daxpy(4 * M_PI * h * h, density_brick, brick_tmp, brick_tmp);

  // y_here = y_paper * 4 * pi / h  (sums directly to update the field and remove the need for 2~3 dscal)
  // Solve A . y = sigma_p
  iter_conv = conj_grad(brick_tmp, y, y, lcg_tol);

  if (iter_conv < 0) {
    error->all(FLERR, "PPPM_MAZE: Conjugate gradient did not converge");
  }

  // phi_(k+1) = phi_p_(k+1) - y
  brick_daxpy(-1.0, y, curr_phi, curr_phi); // curr_phi = curr_phi - y

  return iter_conv; // Return number of iterations for convergence
}

/*
Compute the forces on each particle by computing the field from the potential `curr_phi` using finite differences.
New version computes the field only where the particles are located.
*/
void PPPM_MAZE::fieldforce()
{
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
  
  gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_FIELD,1,sizeof(double),
  gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);
  
  for (i = 0; i < nlocal; i++) {
    nx = part2grid[i][0];
    ny = part2grid[i][1];
    nz = part2grid[i][2];
    dx = nx+shiftone - (x[i][0]-boxlo[0])*delxinv;
    dy = ny+shiftone - (x[i][1]-boxlo[1])*delyinv;
    dz = nz+shiftone - (x[i][2]-boxlo[2])*delzinv;
    
    compute_rho1d(dx,dy,dz);
    
    ekx = eky = ekz = 0.0;
    for (n = nlower; n <= nupper; n++) {
      mz = n + nz;
      z0 = rho1d[2][n];
      for (m = nlower; m <= nupper; m++) {
        my = m + ny;
        y0 = z0 * rho1d[1][m];
        for (l = nlower; l <= nupper; l++) {
          mx = l + nx;
          x0 = y0 * rho1d[0][l];
          
          vdx = (phi[mz][my][mx+1] - phi[mz][my][mx-1]) * 0.5 * delxinv;
          vdy = (phi[mz][my+1][mx] - phi[mz][my-1][mx]) * 0.5 * delyinv;
          vdz = (phi[mz+1][my][mx] - phi[mz-1][my][mx]) * 0.5 * delzinv;
          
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
  }
}

void PPPM_MAZE::compute(int eflag, int vflag)
{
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
  // Ewald has the smoothing baked in the green's function, here we do it explicitly
  smooth_rho();

  // Compute the potential using the Verlet method
  verlet_poisson();

  // Compute the force on the atoms from the potential
  fieldforce();

  // TODO: Add energy calculation
  // TODO: Add virial calculation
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
