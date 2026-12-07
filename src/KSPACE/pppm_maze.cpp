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
  memory->destroy3d_offset(smooth_kernel, nzlo_out,nylo_out,nxlo_out);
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
  memory->create3d_offset(
    smooth_kernel, nzlo_out, nzhi_out, nylo_out, nyhi_out, nxlo_out, nxhi_out, 
    "pppm_maze:smooth_kernel"
  );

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
  return ((i % n) + n) % n;
}

void PPPM_MAZE::set_smooth_kernel()
{
  int nx, ny, nz;
  gc->get_size(nx, ny, nz);

  boxlo = domain->boxlo;

  // Set a gaussian smooth kernel for P3M smoothing
  for (int k = nzlo_out; k <= nzhi_out; ++k) {
    int kk = wrap(k, nz);
    double dk = boxlo[2] + (kk + 0.0) * delzinv; // center of the grid cell in z
    for (int j = nylo_out; j <= nyhi_out; ++j) {
      int jj = wrap(j, ny);
      double dj = boxlo[1] + (jj + 0.0) * delyinv; // center of the grid cell in y
      for (int i = nxlo_out; i <= nxhi_out; ++i) {
        int ii = wrap(i, nx);
        double di = boxlo[0] + (ii + 0.0) * delxinv; // center of the grid cell in x
        std::cout << "Setting smooth kernel at (" << i << ", " << j << ", " << k << ")" << std::endl;
        double dr2 = di * di + dj * dj + dk * dk;
        double alpha = 0.5; // smoothing parameter, can be adjusted
        
        smooth_kernel[k][j][i] = exp(-alpha * dr2);
      }
    }
  }
}

#include <fstream>
#include <string>

void PPPM_MAZE::write_smooth_kernel_vtk()
{
  const int ni = nxhi_out - nxlo_out + 1;
  const int nj = nyhi_out - nylo_out + 1;
  const int nk = nzhi_out - nzlo_out + 1;

  const double dx = 1.0 / delxinv;
  const double dy = 1.0 / delyinv;
  const double dz = 1.0 / delzinv;

  const std::string filename =
      "smooth_kernel.vtk";

  std::ofstream out(filename);
  if (!out) error->one(FLERR, "Could not open VTK output file");

  out << "# vtk DataFile Version 3.0\n"
      << "PPPM_MAZE smooth kernel\n"
      << "ASCII\n"
      << "DATASET STRUCTURED_POINTS\n"
      << "DIMENSIONS " << ni + 1 << ' ' << nj + 1 << ' ' << nk + 1 << '\n'
      << "ORIGIN "
      << boxlo[0] + nxlo_out * dx << ' '
      << boxlo[1] + nylo_out * dy << ' '
      << boxlo[2] + nzlo_out * dz << '\n'
      << "SPACING " << dx << ' ' << dy << ' ' << dz << '\n'
      << "CELL_DATA " << ni * nj * nk << '\n'
      << "SCALARS smooth_kernel double 1\n"
      << "LOOKUP_TABLE default\n";

  // VTK ordering: x varies fastest, then y, then z.
  for (int k = nzlo_out; k <= nzhi_out; ++k)
    for (int j = nylo_out; j <= nyhi_out; ++j)
      for (int i = nxlo_out; i <= nxhi_out; ++i)
        out << smooth_kernel[k][j][i] << '\n';
}
