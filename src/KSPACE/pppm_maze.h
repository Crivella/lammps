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
    enum {
      FORWARD_FIELD,
      FORWARD_LAPLACE,
    };
    PPPM_MAZE(class LAMMPS *);
    // ~PPPM_MAZE() override;

    void init() override;
    void settings(int, char **) override;
    void setup() override;
    void compute(int, int) override;

    // grid communication
    void pack_forward_grid(int, void *, int, int *) override;
    void unpack_forward_grid(int, void *, int, int *) override;
    // void pack_reverse_grid(int, void *, int, int *) override;
    // void unpack_reverse_grid(int, void *, int, int *) override;

  private:
    int n_lcg;    // number of local charge density grid points
    class Grid3d *gc_lcg;
    int nxlo_lcg_in, nylo_lcg_in, nzlo_lcg_in, nxhi_lcg_in, nyhi_lcg_in, nzhi_lcg_in;
    int nxlo_lcg_out, nylo_lcg_out, nzlo_lcg_out, nxhi_lcg_out, nyhi_lcg_out, nzhi_lcg_out;
    int ngc_lcg_buf1, ngc_lcg_buf2;
    double *gc_lcg_buf1, *gc_lcg_buf2;

    
    int do_pppm_compute;    // flag to indicate if the standard PPPM compute should be used
    int do_renormalize;    // flag to indicate if renormalization is applied
    int do_smooth;    // flag to indicate if smoothing is applied
    double lcg_tol;    // tolerance for local charge density convergence
    double smooth_sigma;    // smoothing parameter for charge distribution smoothing
    const char *smooth_type;    // type of smoothing kernel (e.g., "gauss", "wedland")

    // int lcg_cnt_flag;        // flag to indicate if the local charge density has been computed
    // double ***lcg_brick_in;    // local charge density on the grid
    double ***brick_tmp;    // local charge density on the grid
    double ***laplace_tmp;         // Tmp storage for laplace filter
    // double ***laplace_filtered;    // Laplace filtered charge density on the grid

    double ***prev_phi;    // previous electric field
    double ***curr_phi;    // current electric field
    // double ***efield;    // current electric field
    double ***y;                      // MaZe constraints


    void allocate() override;
    void deallocate() override;
    void set_grid_global() override;

    void brick_set(double*** x, double val);
    void brick_copy(double*** src, double*** dst);
    void brick_daxpy(double alpha, double*** x, double*** y, double*** z);
    void brick_dscal(double alpha, double*** x);
    double brick_ddot(double*** x, double*** y);
    double brick_norm_inf(double*** x); public:
    void brick_check_nan(double*** x, const char* name);
    void print222(double*** x, const char* name);

    void laplace_filter(double ***src, double ***dst);
    void verlet_update();
    int verlet_poisson();
    
    void make_rho() override;
    FFT_SCALAR *smooth_kernel;      // smooth kernel for charge distribution smoothing
    // double ***smooth_kernel_brick;    // smooth kernel for charge distribution smoothing
    void set_smooth_kernel();
    void set_smooth_kernel_gauss();
    void set_smooth_kernel_wedland();
    void write_smooth_kernel_vtk();
    void smooth_rho_gauss();
    void smooth_rho_wedland();
    void smooth_rho();
    // void phi_to_field();
    void fieldforce() override;

    double*** r;    // residual
    double*** p;    // search direction
    double*** Ap;   // A*p
    int conj_grad(double ***b, double ***x0, double ***x, double tol);

};

}    // namespace LAMMPS_NS

#endif
#endif
