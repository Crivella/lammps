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

PPPM_MAZE::PPPM_MAZE(LAMMPS *lmp) : PPPM(lmp), prev_electric_field(nullptr), curr_electric_field(nullptr)
{
  // override default settings for PPPM_MAZE

  // Use IK differentiation
  differentiation_flag = 0;

  // Do not use triclinic support
  triclinic_support = 0;
}

PPPM_MAZE::~PPPM_MAZE() {
  // deallocate memory for previous and current electric field
  // memory->destroy(prev_electric_field);
  // memory->destroy(curr_electric_field);
  memory->destroy3d_offset(prev_electric_field, nzlo_out,nylo_out,nxlo_out);
  memory->destroy3d_offset(curr_electric_field, nzlo_out,nylo_out,nxlo_out);
  // memory->destroy3d_offset(smooth_kernel, nzlo_out,nylo_out,nxlo_out);
  memory->destroy(smooth_kernel);
}

void PPPM_MAZE::init()
{
  // call base class init
  PPPM::init();

  std::cout << "PPPM_MAZE: Using analytic differentiation with 2 FFTs" << std::endl;
  std::cout << "ngrid = " << ngrid << std::endl;

  int bytes = PPPM::memory_usage(); // call base class memory usage to account for new allocations
  std::cout << "PPPM_MAZE: Memory usage = " << bytes / (1024.0 * 1024.0) << " MB" << std::endl;

  gc_lcg = new Grid3d(lmp, world, nx_pppm, ny_pppm, nz_pppm);
  gc_lcg->set_stencil_grid(1, 1);  // 1 grid cell in each direction for ghost cells for LCG


  // initialize previous and current electric field to zero
  // std::fill(prev_electric_field, prev_electric_field + 3 * ngrid, 0.0);
  // std::fill(curr_electric_field, curr_electric_field + 3 * ngrid, 0.0);
}

void PPPM_MAZE::allocate()
{
  // call base class allocate
  PPPM::allocate();

  // allocate memory for previous and current electric field
  // memory->create(prev_electric_field, 3 * ngrid, "pppm_maze:prev_electric_field");
  // memory->create(curr_electric_field, 3 * ngrid, "pppm_maze:curr_electric_field");
  memory->create3d_offset(
    prev_electric_field, nzlo_out, nzhi_out, nylo_out, nyhi_out,
    nxlo_out, nxhi_out,
    "pppm_maze:prev_electric_field"
  );
  memory->create3d_offset(
    curr_electric_field, nzlo_out, nzhi_out, nylo_out, nyhi_out, nxlo_out, nxhi_out, 
    "pppm_maze:curr_electric_field"
  );
  memory->create(smooth_kernel, 2*nfft_both, "pppm_maze:smooth_kernel");
  // memory->create3d_offset(
  //   smooth_kernel, nzlo_out, nzhi_out, nylo_out, nyhi_out, nxlo_out, nxhi_out, 
  //   "pppm_maze:smooth_kernel"
  // );

  cout << "nxlo_in = " << nxlo_in << ", nxhi_in = " << nxhi_in << endl;
  cout << "nylo_in = " << nylo_in << ", nyhi_in = " << nyhi_in << endl;
  cout << "nzlo_in = " << nzlo_in << ", nzhi_in = " << nzhi_in << endl;

  cout << "nxlo_out = " << nxlo_out << ", nxhi_out = " << nxhi_out << endl;
  cout << "nylo_out = " << nylo_out << ", nyhi_out = " << nyhi_out << endl;
  cout << "nzlo_out = " << nzlo_out << ", nzhi_out = " << nzhi_out << endl;

  // flush output to ensure that the above messages are printed before any potential errors occur
  std::cout << std::flush;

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

  fft1->compute(work1,work1,1);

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
