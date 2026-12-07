/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef KSPACE_CLASS
// clang-format off
KSpaceStyle(pppm_maze,PPPM_MAZE);
// clang-format on
#else

#ifndef LMP_PPPM_MAZE_H
#define LMP_PPPM_MAZE_H

#include "pppm.h"
#include "lmpfftsettings.h"    // IWYU pragma: export

namespace LAMMPS_NS {

class PPPM_MAZE : public PPPM {
 public:
  PPPM_MAZE(class LAMMPS *);
  ~PPPM_MAZE() override;

  void init() override;
  void allocate() override;
  void setup() override;

  void make_rho() override;

 private:
  class Grid3d *gc_lcg;
  int nxlo_lcg_in, nylo_lcg_in, nzlo_lcg_in, nxhi_lcg_in, nyhi_lcg_in, nzhi_lcg_in;
  int nxlo_lcg_out, nylo_lcg_out, nzlo_lcg_out, nxhi_lcg_out, nyhi_lcg_out, nzhi_lcg_out;
  int ngc_buf1, ngc_buf2;
  double *gc_lcg_buf1, *gc_lcg_buf2;

  double ***prev_electric_field;    // previous electric field
  double ***curr_electric_field;    // current electric field

  FFT_SCALAR *smooth_kernel;    // smooth kernel for charge distribution smoothing

  void set_smooth_kernel();
  void write_smooth_kernel_vtk();

  // void settings(int, char **) override;
  // void init() override;
  // void setup() override;
  // void reset_grid() override;
  // void compute(int, int) override;
  // int timing_1d(int, double &) override;
  // int timing_3d(int, double &) override;
  // double memory_usage() override;

  // void compute_group_group(int, int, int) override;

};

}    // namespace LAMMPS_NS

#endif
#endif
