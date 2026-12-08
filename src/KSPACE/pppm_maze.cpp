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

#define LCG_MAX_ITER 10000

PPPM_MAZE::PPPM_MAZE(LAMMPS *lmp) : PPPM(lmp), 
  gc_lcg(nullptr), gc_lcg_buf1(nullptr), gc_lcg_buf2(nullptr),
  // laplace_filtered(nullptr),
  laplace_tmp(nullptr),
  // lcg_brick_in(nullptr),
  lcg_brick_tmp(nullptr),
  prev_electric_field(nullptr), curr_electric_field(nullptr), y(nullptr),
  r(nullptr), p(nullptr), Ap(nullptr),
  smooth_kernel(nullptr)
{
  // override default settings for PPPM_MAZE

  // Use IK differentiation
  differentiation_flag = 0;

  // Do not use triclinic support
  triclinic_support = 0;

  // gc_lcg = nullptr;
  // lcg_brick_in = nullptr;
  // lcg_brick_tmp = nullptr;
  // prev_electric_field = nullptr;
  // curr_electric_field = nullptr;
  // gc_lcg_buf1 = nullptr;
  // gc_lcg_buf2 = nullptr;

  // override default settings for PPPM_MAZE

  // Use IK differentiation
  differentiation_flag = 0;

  // Do not use triclinic support
  triclinic_support = 0;
}

void PPPM_MAZE::init()
{
  // call base class init
  PPPM::init();

  std::cout << "PPPM_MAZE: Using analytic differentiation with 2 FFTs" << std::endl;
  std::cout << "ngrid = " << ngrid << std::endl;

  int bytes = PPPM::memory_usage(); // call base class memory usage to account for new allocations
  std::cout << "PPPM_MAZE: Memory usage = " << bytes / (1024.0 * 1024.0) << " MB" << std::endl;

  // initialize previous and current electric field to zero
  // std::fill(prev_electric_field, prev_electric_field + 3 * ngrid, 0.0);
  // std::fill(curr_electric_field, curr_electric_field + 3 * ngrid, 0.0);
}

void PPPM_MAZE::allocate()
{
  // call base class allocate
  PPPM::allocate();

  gc_lcg = new Grid3d(lmp, world, nx_pppm, ny_pppm, nz_pppm);
  // std::cout << "PPPM_MAZE: Allocating LCG grid with dimensions: "
  //           << nx_pppm << " x " << ny_pppm << " x " << nz_pppm << std::endl << std::flush;
  gc_lcg->set_stencil_grid(1, 1);  // 1 grid cell in each direction for ghost cells for LCG

  gc_lcg->setup_grid(
    nxlo_lcg_in, nxhi_lcg_in, nylo_lcg_in, nyhi_lcg_in, nzlo_lcg_in, nzhi_lcg_in,
    nxlo_lcg_out, nxhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nzlo_lcg_out, nzhi_lcg_out
    // nxlo_lcg_in, nylo_lcg_in, nzlo_lcg_in,
    // nxhi_lcg_in, nyhi_lcg_in, nzhi_lcg_in,
    // nxlo_lcg_out, nylo_lcg_out, nzlo_lcg_out,
    // nxhi_lcg_out, nyhi_lcg_out, nzhi_lcg_out
  );
  gc_lcg->setup_comm(ngc_lcg_buf1, ngc_lcg_buf2);

  if (nxlo_in != nxlo_lcg_in || nxhi_in != nxhi_lcg_in ||
      nylo_in != nylo_lcg_in || nyhi_in != nyhi_lcg_in ||
      nzlo_in != nzlo_lcg_in || nzhi_in != nzhi_lcg_in) {
    std::cout << "PPPM_MAZE: PPPM grid bounds: "
              << nxlo_in << " " << nxhi_in << " "
              << nylo_in << " " << nyhi_in << " "
              << nzlo_in << " " << nzhi_in << std::endl;
    std::cout << "PPPM_MAZE: LCG grid bounds: "
              << nxlo_lcg_in << " " << nxhi_lcg_in << " "
              << nylo_lcg_in << " " << nyhi_lcg_in << " "
              << nzlo_lcg_in << " " << nzhi_lcg_in << std::endl;
    error->all(FLERR, "PPPM_MAZE: LCG grid does not match PPPM grid");
  }

  memory->create(gc_lcg_buf1, ngc_lcg_buf1, "pppm_maze:gc_lcg_buf1");
  memory->create(gc_lcg_buf2, ngc_lcg_buf2, "pppm_maze:gc_lcg_buf2");

  // allocate memory for previous and current electric field
  memory->create3d_offset(
    prev_electric_field, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out,
    "pppm_maze:prev_electric_field"
  );
  memory->create3d_offset(
    curr_electric_field, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, 
    "pppm_maze:curr_electric_field"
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

  memory->create3d_offset(r, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:r");
  memory->create3d_offset(p, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:p");
  memory->create3d_offset(Ap, nzlo_lcg_out, nzhi_lcg_out, nylo_lcg_out, nyhi_lcg_out, nxlo_lcg_out, nxhi_lcg_out, "pppm_maze:Ap");

  memory->create(smooth_kernel, 2*nfft_both, "pppm_maze:smooth_kernel");

  cout << "nxlo_in = " << nxlo_in << ", nxhi_in = " << nxhi_in << endl;
  cout << "nylo_in = " << nylo_in << ", nyhi_in = " << nyhi_in << endl;
  cout << "nzlo_in = " << nzlo_in << ", nzhi_in = " << nzhi_in << endl;

  cout << "nxlo_out = " << nxlo_out << ", nxhi_out = " << nxhi_out << endl;
  cout << "nylo_out = " << nylo_out << ", nyhi_out = " << nyhi_out << endl;
  cout << "nzlo_out = " << nzlo_out << ", nzhi_out = " << nzhi_out << endl;

  // flush output to ensure that the above messages are printed before any potential errors occur
  std::cout << std::flush;
}

void PPPM_MAZE::deallocate()
{
  // std::cout << "PPPM_MAZE: Deallocating memory..." << std::endl;
  // call base class deallocate
  PPPM::deallocate();
  
  delete gc_lcg;

  memory->destroy(gc_lcg_buf1);
  memory->destroy(gc_lcg_buf2);

  memory->destroy3d_offset(prev_electric_field, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
  memory->destroy3d_offset(curr_electric_field, nzlo_lcg_out, nylo_lcg_out, nxlo_lcg_out);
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

  set_smooth_kernel();
  write_smooth_kernel_vtk();

  // additional setup for PPPM_MAZE if needed
  std::cout << "PPPM_MAZE: Setup complete." << std::endl;
}

int wrap(int i, int n) {
  // return i;
  return i > n / 2 ? i - n : i;
}

void PPPM_MAZE::set_smooth_kernel()
{
  int nx, ny, nz;
  bigint ngridtotal = (bigint) nx_pppm * ny_pppm * nz_pppm;
  double scaleinv = 1.0/ngridtotal;

  gc->get_size(nx, ny, nz);

  for (int i=0; i<3; ++i) {
    std::cout << "Box dimension " << i << ": " << domain->boxlo[i] << " to " << domain->boxhi[i] << std::endl;
  }

  boxlo = domain->boxlo;

  // double ***smooth_kernel_real;
  // memory->create3d_offset(
  //   smooth_kernel_real, nzlo_out, nzhi_out, nylo_out, nyhi_out, nxlo_out, nxhi_out,
  //   "pppm_maze:smooth_kernel_real"
  // );

  // Set a gaussian smooth kernel for P3M smoothing
  for (int k = nzlo_in; k <= nzhi_in; ++k) {
    int kk = wrap(k, nz);
    double dk = boxlo[2] + (kk + 0.0) * delzinv; // center of the grid cell in z
    for (int j = nylo_in; j <= nyhi_in; ++j) {
      int jj = wrap(j, ny);
      double dj = boxlo[1] + (jj + 0.0) * delyinv; // center of the grid cell in y
      for (int i = nxlo_in; i <= nxhi_in; ++i) {
        int ii = wrap(i, nx);
        double di = boxlo[0] + (ii + 0.0) * delxinv; // center of the grid cell in x
        // std::cout << "Setting smooth kernel at (" << i << ", " << j << ", " << k << ")" << std::endl;
        double dr2 = di * di + dj * dj + dk * dk;
        // alpha = 1 / (2 * sigma^2),  sigma = smoothing_sigma / delxinv (assuming uniform grid spacing)
        double alpha = 100.5; // smoothing parameter, can be adjusted
        
        density_brick[k][j][i] = exp(-alpha * dr2);
      }
    }
  }

  gc->reverse_comm(Grid3d::KSPACE,this,REVERSE_RHO,1,sizeof(FFT_SCALAR),
                   gc_buf1,gc_buf2,MPI_FFT_SCALAR);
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
    smooth_kernel[i] = work1[i] * scaleinv; // Normalize by total number of grid points
  }
}

void PPPM_MAZE::make_rho()
{
  // call base class make_rho
  PPPM::make_rho();

  int n;

  // all procs communicate density values from their ghost cells
  //   to fully sum contribution in their 3d bricks
  // remap from 3d decomposition to FFT decomposition
  gc->reverse_comm(Grid3d::KSPACE,this,REVERSE_RHO,1,sizeof(FFT_SCALAR),
                   gc_buf1,gc_buf2,MPI_FFT_SCALAR);
  brick2fft();

  // Bring density values in complex space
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

  // Bring density values back to 3d brick
  n = 0;

  // Zero out the density_brick before filling it with new values to make sure ghost cells are properly handled
  for (int iz = nzlo_out; iz <= nzhi_out; ++iz) {
    for (int iy = nylo_out; iy <= nyhi_out; ++iy) {
      for (int ix = nxlo_out; ix <= nxhi_out; ++ix) {
        density_brick[iz][iy][ix] = 0.0;
      }
    }
  }

  for (int iz = nzlo_in; iz < nzhi_in; ++iz) {
    for (int iy = nylo_in; iy < nyhi_in; ++iy) {
      for (int ix = nxlo_in; ix < nxhi_in; ++ix) {
        // std::cout << "Setting density_brick at (" << ix << ", " << iy << ", " << iz << ") from work2[" << n << "]" << std::endl;
        density_brick[iz][iy][ix] = work2[n];
        // density_brick[iz][iy][ix] = -100;
        n += 2; // Skip imaginary part
      }
    }
  }

  // additional operations for PPPM_MAZE if needed
  std::cout << "PPPM_MAZE: make_rho complete." << std::endl;
}
/* dst = A . src  where A is the Laplace operator */
void PPPM_MAZE::laplace_filter(double ***src, double ***dst) {
  int i, j, k;

  double **km1, **kp1;
  double *jm1, *jp1;

  // Copy src to laplace_tmp as the array that allows for ghost cell communication
  lcg_copy(src, laplace_tmp);
  gc_lcg->forward_comm(Grid3d::KSPACE,this,FORWARD_LAPLACE,1,sizeof(double),
                     gc_lcg_buf1,gc_lcg_buf2,MPI_DOUBLE);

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
  // std::cout << "PPPM_MAZE: Laplace filter applied." << std::endl;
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

void PPPM_MAZE::verlet_update()
{
  double app;
  // double **ptr1, *ptr2;
  for (int iz=nzlo_lcg_in; iz<=nzhi_lcg_in; ++iz) {
    for (int iy=nylo_lcg_in; iy<=nyhi_lcg_in; ++iy) {
      for (int ix=nxlo_lcg_in; ix<=nxhi_lcg_in; ++ix) {
        app = curr_electric_field[iz][iy][ix];
        curr_electric_field[iz][iy][ix] = 2.0 * app - prev_electric_field[iz][iy][ix];
        prev_electric_field[iz][iy][ix] = app;
      }
    }
  }
}

int PPPM_MAZE::verlet_poisson()
{
  int i, j, k;
  int iter_conv;
  double h = 1.0 / delxinv; // Assuming uniform grid spacing in all directions
  // Update previous and current electric fields using Verlet integration

  if (delxinv != delyinv || delxinv != delzinv) {
    error->all(FLERR, "PPPM_MAZE: Non-uniform grid spacing is not supported in verlet_poisson");
  }

  // std::cout << "PPPM_MAZE: Performing Verlet update on electric field..." << std::endl;
  verlet_update();
  
  // std::cout << "PPPM_MAZE: Applying Laplace filter to current electric field..." << std::endl;
  // Apply Laplace filter to current electric field
  // lcg_copy(curr_electric_field, lcg_brick_in);
  laplace_filter(curr_electric_field, lcg_brick_tmp);

  // double ***tmp;
  // memory->create(tmp, nzhi_lcg_in-nzlo_lcg_in+1, nyhi_lcg_in-nylo_lcg_in+1, nxhi_lcg_in-nxlo_lcg_in+1, "pppm_maze:tmp");

  // std::cout << "PPPM_MAZE: Adding source term to Laplace filter result..." << std::endl;
  // sigma_p = A . phi + 4 * pi * rho / eps
  for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        lcg_brick_tmp[k][j][i] += 4.0 * M_PI * density_brick[k][j][i] * delxinv;
      }
    }
  }

  // std::cout << "PPPM_MAZE: Solving Poisson equation using conjugate gradient method..." << std::endl;
  iter_conv = conj_grad(lcg_brick_tmp, y, y, 1e-6);

  if (iter_conv < 0) {
    error->all(FLERR, "PPPM_MAZE: Conjugate gradient did not converge");
  }

  // std::cout << "PPPM_MAZE: Conjugate gradient converged in " << iter_conv << " iterations." << std::endl;
  // std::cout << "PPPM_MAZE: Updating current electric field with solution from conjugate gradient..." << std::endl;
  for (k = nzlo_lcg_in; k <= nzhi_lcg_in; ++k) {
    for (j = nylo_lcg_in; j <= nyhi_lcg_in; ++j) {
      for (i = nxlo_lcg_in; i <= nxhi_lcg_in; ++i) {
        curr_electric_field[k][j][i] -= y[k][j][i];
      }
    }
  }

  return iter_conv; // Return number of iterations for convergence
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

  MPI_Allreduce(&sum, &sum, 1, MPI_DOUBLE, MPI_SUM, world);

  return sum;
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

  MPI_Allreduce(&max, &max, 1, MPI_DOUBLE, MPI_MAX, world);

  return max;
}


int PPPM_MAZE::conj_grad(double ***b, double ***x0, double ***x, double tol) {
  // Implement the conjugate gradient method to solve Ax = b
  // where A is the Laplace operator, x0 is the initial guess, and tol is the tolerance for convergence

  long int size = nx_pppm * ny_pppm * nz_pppm; // Total number of grid points

  // std::cout << "CHECK 0 " << std::endl << std::flush;
  int sqrt_size = static_cast<int>(std::sqrt(size));
  // std::cout << "CHECK 0 1 " << sqrt_size << std::endl << std::flush;
  int max_iter = std::max(static_cast<int>(std::sqrt(size)), LCG_MAX_ITER);
  int iter = 0, res = -1;
  double alpha, beta, r_dot_v, rn_dot_rn, rn_dot_vn;

  // Allow for inplace computation by having b == x
  // std::cout << "CHECK 0 2 " << std::endl << std::flush;
  laplace_filter(x0, r);  // r = A . x
  // std::cout << "CHECK 1 " << std::endl << std::flush;
  // r = A . x - b
  lcg_daxpy(-1.0, b, r, r);  // r = A . x - b
  
  // std::cout << "CHECK 2 " << std::endl << std::flush;
  if (x != x0) {
    lcg_copy(x0, x);
  }
  
  // std::cout << "CHECK 3 " << std::endl << std::flush;
  // p = -v = -(P^-1 . r) = - ( -r / 6.0 ) = r / 6.0
  lcg_dscal(1.0 / 6.0, r);  // r = r / 6.0
  
  // std::cout << "CHECK 4 " << std::endl << std::flush;
  // Since v = P^-1 . r = -r / 6.0 we do not need to ever compute v
  // We can also remove 2 dot products per iteration by computing
  //   r_dot_v and rn_dot_vn directly from the previous values
  r_dot_v = - lcg_ddot(r, p);  // <r, v>
  
  while (iter < max_iter) {
    // std::cout << "CHECK 5 1 " << std::endl << std::flush;
    laplace_filter(p, Ap);  // Ap = A . p
    
    // std::cout << "CHECK 5 2 " << std::endl << std::flush;
    alpha = r_dot_v / lcg_ddot(p, Ap);  // alpha = <r, v> / <p, Ap>
    
    // std::cout << "CHECK 5 3 " << std::endl << std::flush;
    lcg_daxpy(alpha, p, x, x);  // x_new = x + alpha * p
    // std::cout << "CHECK 5 4 " << std::endl << std::flush;
    lcg_daxpy(-alpha, Ap, r, r);  // r_new = r - alpha * Ap
    
    // std::cout << "CHECK 5 5 " << std::endl << std::flush;
    rn_dot_rn = lcg_ddot(r, r);
    if (lcg_norm_inf(r) <= tol) {
      res = iter;
      break;
    }

    rn_dot_vn = - rn_dot_rn / 6.0;  // <r_new, v_new> = - <r_new, r_new> / 6.0
    beta = rn_dot_vn / r_dot_v;  // beta = <r_new, v_new> / <r, v>
    r_dot_v = rn_dot_vn;

    lcg_dscal(beta, p);  // p_new = beta * p
    lcg_daxpy(1.0 / 6.0, r, p, p);  // p = p - v = p + r / 6.0

    iter++;
  }

  return res;  // Return the number of iterations taken to converge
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

  // Compute the electric field using the Verlet method
  int iter_conv = verlet_poisson();

  // TODO: Add force computation and energy calculation

  std::cout << "PPPM_MAZE: Convergence achieved in " << iter_conv << " iterations." << std::endl;
}

void PPPM_MAZE::pack_forward_grid(int which, void *vbuf, int nlist, int *list)
{
  auto *buf = (double *) vbuf;
  double *src;

  // std::cout << "PPPM_MAZE: Packing forward grid for which = " << which << ", nlist = " << nlist << std::endl;
  
  if (which == FORWARD_LAPLACE) {
    src = &laplace_tmp[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
  } else if (which == FORWARD_FIELD) {
    src = &curr_electric_field[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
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
    dest = &curr_electric_field[nzlo_lcg_out][nylo_lcg_out][nxlo_lcg_out];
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
