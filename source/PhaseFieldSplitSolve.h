/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver class of the staggered u-d scheme (members defined in
// solver_*.cc, explicitly instantiated for dim = 2 and 3)

#ifndef PHASEFIELD_PHASEFIELDSPLITSOLVE_H
#define PHASEFIELD_PHASEFIELDSPLITSOLVE_H

#include <deal.II/base/logstream.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/quadrature_point_data.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgp_monomial.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/block_sparse_matrix.h>
#include <deal.II/lac/block_vector.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/packaged_operation.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/precondition_selector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_selector.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include <deal.II/physics/elasticity/standard_tensors.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <list>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "ConstitutiveFunctions.h"
#include "DirectSolver.h"
#include "MaterialModel.h"
#include "Parameters.h"
#include "PointHistory.h"
#include "Postprocessing.h"
#include "Selections.h"
#include "SpectrumDecomposition.h"
#include "Time.h"
#include "Utilities.h"

namespace PhaseField
{
  using namespace dealii;

  // Per-cell output of the u- and d-assembly workers: the cell vector,
  // the DoF indices and, with with_matrix, the cell matrix. WorkStream copies
  // this object for every cell, so the residual-only version
  // (with_matrix = false) has no matrix member at all.
  template <bool with_matrix>
  struct CellMatrixMember
  {};

  template <>
  struct CellMatrixMember<true>
  {
    FullMatrix<double> m_cell_matrix;
  };

  template <bool with_matrix>
  struct PerTaskData_Assembly : CellMatrixMember<with_matrix>
  {
    Vector<double>                       m_cell_rhs;
    std::vector<types::global_dof_index> m_local_dof_indices;

    explicit PerTaskData_Assembly(const unsigned int dofs_per_cell)
      : m_cell_rhs(dofs_per_cell)
      , m_local_dof_indices(dofs_per_cell)
    {
      if constexpr (with_matrix)
        this->m_cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
    }

    void
    reset()
    {
      if constexpr (with_matrix)
        this->m_cell_matrix = 0.0;
      m_cell_rhs = 0.0;
    }
  };

  template <int dim>
  class PhaseFieldSplitSolve
  {
  public:
    PhaseFieldSplitSolve(const std::string &input_file);

    virtual ~PhaseFieldSplitSolve() = default;
    void
    run();

  private:
    using IteratorTuple =
      std::tuple<typename DoFHandler<dim>::active_cell_iterator,
                 typename DoFHandler<dim>::active_cell_iterator>;

    using IteratorPair = SynchronousIterators<IteratorTuple>;

    struct ScratchData_U;

    struct ScratchData_D;

    struct PerTaskData_UQPH;
    struct ScratchData_UQPH;

    Parameters::AllParameters m_parameters;
    Triangulation<dim>        m_triangulation;

    CellDataStorage<typename Triangulation<dim>::cell_iterator,
                    PointHistory<dim>>
      m_quadrature_point_history;

    Time          m_time;
    std::ofstream m_logfile;
    // Wall-time sections, opened with TimerOutput::Scope (closed at the end
    // of the block, also on exceptions). Sections overlap, so the percentages
    // add up to more than 100%: "Subproblem X: total" contains the
    // assembly, solve and quadrature point update sections called inside
    // it, "Staggered acceleration or relaxation" contains the subproblem
    // solves of the over-relaxation step. The "assemble RHS" sections also
    // count the residual checks of the staggered loop, which lie outside the
    // totals, so a total can be smaller than the sum of its inner sections.
    mutable TimerOutput m_timer;

    DoFHandler<dim> m_dof_handler_u;
    DoFHandler<dim> m_dof_handler_d;

    FESystem<dim> m_fe_u;
    FESystem<dim> m_fe_d;

    const QGauss<dim>     m_qf_cell;
    const QGauss<dim - 1> m_qf_face;
    const unsigned int    m_n_q_points;

    double m_vol_reference;

    AffineConstraints<double> m_constraints_u;
    SparsityPattern           m_sparsity_pattern_u;
    SparseMatrix<double>      m_tangent_matrix_u;
    Vector<double>            m_system_rhs_u;
    Vector<double>            m_solution_u;
    Vector<double>            m_solution_previous_u;

    // Direct solvers for the u and d subproblems: Cholesky (CHOLMOD) with
    // LU (UMFPACK) fallback; orderings are reused while the mesh is unchanged
    usr_direct_solver::SymmetricDirectSolver m_direct_solver_u;
    usr_direct_solver::SymmetricDirectSolver m_direct_solver_d;

    // line search statistics of the u-Newton (whole run): Newton steps with
    // a step length < 1, and the total number of step halvings
    unsigned int m_n_damped_newton_steps_u = 0;
    unsigned int m_n_step_halvings_u       = 0;
    // the same for the d-Newton, plus the Newton steps without line search
    // because the projected step was no descent direction (whole run)
    unsigned int m_n_damped_newton_steps_d = 0;
    unsigned int m_n_step_halvings_d       = 0;
    unsigned int m_n_line_search_skipped_d = 0;
    // Anderson steps rejected in run(): residual increased / step against
    // the plain staggered increment ("Reject reversing Anderson step")
    unsigned int m_n_anderson_rejected_residual  = 0;
    unsigned int m_n_anderson_rejected_reversing = 0;
    // hanging-node DoFs of d found outside the bounds by
    // project_phasefield_onto_bounds before the hanging-node constraints were
    // re-imposed (whole run)
    mutable unsigned int m_n_hanging_dofs_out_of_bounds_d = 0;
    // DoFs where the accelerated d exceeded 1 and was replaced (whole run)
    unsigned int m_n_upper_limited_dofs_d = 0;
    // messages of line searches that hit the halving cap, written to the log
    // after the row of the staggered iteration
    std::vector<std::string> m_line_search_messages_u;
    std::vector<std::string> m_line_search_messages_d;
    // IMPORTANT: these two solvers store the fill-reducing orderings and
    // index maps of the current sparsity patterns. Every place that rebuilds
    // a sparsity pattern must call reset() on the matching solver. Currently
    // that is setup_system_u/d, which setup_system() calls, also after
    // adaptive mesh refinement; any new place must do the same.
    // The automatic check in factorize() only detects a change of the matrix
    // size or of the number of nonzeros: a new pattern with the same size
    // and number of nonzeros would silently give wrong solutions.

    AffineConstraints<double> m_constraints_d;
    // hanging-node constraints of d only (no Dirichlet part), to re-impose
    // them on the total phase field after a projection onto the bounds
    AffineConstraints<double> m_hanging_node_constraints_d;
    SparsityPattern           m_sparsity_pattern_d;
    SparseMatrix<double>      m_tangent_matrix_d;
    Vector<double>            m_system_rhs_d;
    Vector<double>            m_solution_d;
    Vector<double>            m_solution_previous_d;


    // constants per material region, shared by the quadrature points
    std::map<unsigned int, std::shared_ptr<const MaterialParameters>>
      m_region_material_parameters;
    // model choices of the prm file used in the material update
    MaterialModelSettings m_material_model_settings;


    std::vector<std::pair<double, std::vector<double>>>
      m_history_reaction_force;
    std::vector<std::pair<double, std::array<double, 3>>> m_history_energy;

    // (time, file name) of every .vtu written so far, for the .pvd record;
    // output bookkeeping only, hence mutable (output_results() is const)
    mutable std::vector<std::pair<double, std::string>> m_vtu_times_and_names;

    // checkpoint files written by this run, oldest first ("Checkpoints kept")
    std::vector<std::string> m_checkpoint_files_written;

    // notes of check_surface_traction_constraints(), found inside the
    // iteration table and printed after the step summary line
    std::string m_boundary_load_note;

    void
    make_grid();
    void
    make_grid_case_1();
    void
    make_grid_case_2();
    void
    make_grid_case_3();
    void
    make_grid_case_4();

    void
    setup_system();
    void
    setup_system_u();
    void
    setup_system_d();

    unsigned int
    displacement_step(unsigned int itr_stagger);
    void
    make_constraints_u(const unsigned int it_nr,
                       const unsigned int itr_stagger);
    void
    check_surface_traction_constraints();
    void
    assemble_system_u();
    template <bool with_matrix>
    void
    assemble_one_cell_u(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      ScratchData_U                                        &scratch,
      PerTaskData_Assembly<with_matrix>                    &data) const;
    void
    assemble_rhs_u();
    unsigned int
    solve_nonlinear_newton_u(Vector<double> &solution_delta_u,
                             unsigned int    itr_stagger);
    void
    solve_linear_system_u(Vector<double> &newton_update_u);
    // CG with the preconditioner of subsection Linear solver, relative
    // tolerance 1e-10 of the right-hand side
    void
    solve_with_cg(const SparseMatrix<double> &matrix,
                  Vector<double>             &solution,
                  const Vector<double>       &rhs) const;

    unsigned int
    phasefield_step(unsigned int itr_stagger);
    void
    make_constraints_d(const unsigned int it_nr,
                       const unsigned int itr_stagger);
    void
    assemble_system_d();
    template <bool with_matrix>
    void
    assemble_one_cell_d(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      ScratchData_D                                        &scratch,
      PerTaskData_Assembly<with_matrix>                    &data) const;
    void
    assemble_rhs_d();
    unsigned int
    solve_nonlinear_newton_d(Vector<double> &solution_delta_d,
                             unsigned int    itr_stagger);
    void
    solve_linear_system_d(Vector<double> &newton_update_d);

    // Lower bound of the phase field ("Phase-field lower bound"). Returns
    // false (and leaves lower_bound untouched) if no bound is enforced.
    bool
    get_phasefield_lower_bound(Vector<double> &lower_bound) const;
    // Upper bound of the phase field ("Phase-field upper bound"): true if
    // d <= 1 is enforced.
    bool
    has_phasefield_upper_bound() const;
    // Project d onto the enforced bounds (unconstrained DoFs only).
    void
    project_phasefield_onto_bounds(Vector<double> &phasefield) const;
    // After over-relaxation or Anderson acceleration (only if a lower bound
    // is enforced): where the accelerated d exceeds 1, take the d of the
    // sub-solve instead (unaccelerated), so the extrapolation cannot push d
    // above 1. Counts the limited DoFs in m_n_upper_limited_dofs_d.
    void
    limit_accelerated_phasefield(Vector<double>       &accelerated,
                                 const Vector<double> &unaccelerated);
    // With "Phase-field lower bound = previous step", d >= d_n enforces
    // irreversibility, and the crack driving force is the current positive
    // strain energy instead of the history maximum H (no threshold floor:
    // the elastic threshold follows from the bound at d = 0).
    bool
    use_current_crack_driving_force() const;
    // Zero the entries of a phase-field right-hand side (-dE/dd, as
    // m_system_rhs_d from assemble_rhs_d or assemble_system_d) at DoFs where
    // the lower bound is active, i.e. d is at the bound and the residual
    // pushes d below it. There the entry is the contact force (Lagrange
    // multiplier) of the bound, not a residual.
    void
    zero_phasefield_residual_at_active_bound(Vector<double> &rhs) const;

    void
    update_history_field_step();

    void
    output_results() const;

    // path of a ParaView output file inside 'VTU output directory'
    std::string
    vtu_output_path(const std::string &file_name) const;

    void
    setup_qph();

    void
    update_qph_incremental(const Vector<double> &solution_delta_u,
                           const Vector<double> &solution_delta_d);

    void
    update_qph_incremental_one_cell(const IteratorPair &synchronous_iterators,
                                    ScratchData_UQPH   &scratch,
                                    PerTaskData_UQPH   &data);

    void
    copy_local_to_global_UQPH(const PerTaskData_UQPH & /*data*/)
    {}

    bool
    local_refine_and_solution_transfer();

    Vector<double>
    get_total_solution_u(const Vector<double> &solution_delta_u) const;

    Vector<double>
    get_total_solution_d(const Vector<double> &solution_delta_d) const;

    // Should not make this function const
    void
    check_material_data();

    // material data of a region (throws if the mesh has a region without data)
    const MaterialParameters &
    material_parameters(const unsigned int material_id) const;



    // Iteration table of the staggered scheme in the log. Header and rows
    // use the same column widths (spaces only, no tabs): label (iteration
    // number, AA = Anderson acceleration, AA rej = rejected, OR =
    // over-relaxation), u-Newton and d-Newton (iterations, residual,
    // increment), staggered residuals and increments of u, d, energy.
    void
    print_conv_header();

    void
    print_conv_rule();

    void
    log_row_label(const std::string &label);

    void
    log_newton_columns(const unsigned int its,
                       const double       residual,
                       const double       increment);

    void
    log_newton_blank();

    void
    log_staggered_columns(const double residual_u,
                          const double residual_d,
                          const double increment_u,
                          const double increment_d,
                          const double energy);

    // a message below the table row it belongs to (or in the step summary)
    void
    log_message(const std::string &message);

    // the parameter file (all entries) and the derived model quantities
    void
    print_parameter_information();

    // "    key = value" line of the derived quantities, keys aligned
    template <typename T>
    void
    log_key_value(const std::string &key, const T &value)
    {
      std::ostringstream text;
      text << std::setprecision(6) << value;
      m_logfile << "    " << std::left << std::setw(30) << key << std::right
                << "= " << text.str() << std::endl;
    }

    void
    calculate_reaction_force(unsigned int face_ID);

    void
    write_history_data();

    // run statistics of the summary that live in run() (written to and read
    // from checkpoints)
    struct RunStatistics
    {
      unsigned int total_outer_loop_iters  = 0;
      unsigned int total_linear_solves     = 0;
      unsigned int max_outer_loop_iters    = 0;
      unsigned int max_outer_loop_timestep = 0;
    };

    void
    write_checkpoint(const RunStatistics &statistics);

    void
    read_checkpoint(RunStatistics &statistics);

    double
    calculate_energy_functional() const;

    double
    calculate_external_work_u(const Vector<double> &displacement) const;

    bool
    surface_traction_active() const;

    double
    current_surface_normal_traction() const;

    double
    line_search_newton_u(Vector<double>       &solution_delta_u,
                         const Vector<double> &newton_update_u,
                         const unsigned int    iter_stagger);

    double
    crack_driving_force(const PointHistory<dim> &qph,
                        const bool               current_driving_force) const;

    std::vector<double>
    crack_driving_force_at_qps() const;

    double
    calculate_energy_d(const std::vector<double> &driving_force) const;

    double
    line_search_newton_d(Vector<double>       &solution_delta_d,
                         const Vector<double> &newton_update_d,
                         const Vector<double> &minus_residual_d,
                         const unsigned int    iter_stagger);

    std::pair<double, double>
    calculate_total_strain_energy_and_crack_energy_dissipation() const;

    // State of the staggered iteration of one time step (one refinement
    // pass): previous iterate, increments, Anderson history, norms
    struct StaggeredIterate
    {
      StaggeredIterate(const types::global_dof_index n_dofs_u,
                       const types::global_dof_index n_dofs_d)
        : u_prev_iter(n_dofs_u)
        , d_prev_iter(n_dofs_d)
        , u_diff(n_dofs_u)
        , d_diff(n_dofs_d)
        , u_anderson(n_dofs_u)
        , d_anderson(n_dofs_d)
      {}

      // Anderson history: the oldest vector is at the front of the list,
      // the newest at the back
      //   [u1, u2, u3]
      //     ^       ^
      //   front    back
      void
      clear_history()
      {
        delta_u_list.clear();
        delta_d_list.clear();
        u_list.clear();
        d_list.clear();
      }

      // iterate at the end of the previous staggered iteration
      Vector<double> u_prev_iter, d_prev_iter;
      // increments of this staggered iteration (constrained entries zeroed
      // by evaluate_staggered_iterate)
      Vector<double> u_diff, d_diff;
      // work vectors of the Anderson step
      Vector<double> u_anderson, d_anderson;

      std::list<Vector<double>> delta_u_list, delta_d_list;
      std::list<Vector<double>> u_list, d_list;

      double u_inc_l2      = 0.0;
      double u_residual_l2 = 0.0;
      double d_inc_l2      = 0.0;
      double d_residual_l2 = 0.0;

      double total_residual_l2          = 0.0;
      double total_residual_l2_previous = 0.0;
      // energies of the "Energy" convergence criterion: after the first
      // staggered iteration and at the end of the previous one
      double energy_functional_first    = 0.0;
      double energy_functional_previous = 0.0;
      double energy_functional          = 0.0;

      unsigned int linear_solves = 0;

      // switching between Anderson acceleration and over-relaxation
      bool         relaxation_flag                = false;
      unsigned int consecutive_residual_reduction = 0;
      // set once a sub-solve hits its cap in this time step (if the
      // safeguard is on): over-relaxation and Anderson acceleration would
      // extrapolate from an unconverged sub-solve, which can blow up during
      // unstable crack growth; plain staggered iterations are used for the
      // rest of the step
      bool acceleration_suspended = false;
    };

    // solutions, total residual and energy of an iterate, to restore it
    // after a rejected Anderson or over-relaxation step
    struct StaggeredBackup
    {
      Vector<double> u, d;
      double         total_residual_l2;
      double         energy_functional;
    };

    StaggeredBackup
    save_iterate(const StaggeredIterate &iterate) const;

    // restores the solutions and brings the QP data back to them
    void
    restore_iterate(const StaggeredBackup &backup, StaggeredIterate &iterate);

    // residuals of the current solutions, constrained entries of residuals
    // and increments zeroed, d residual zeroed at the active bound, norms,
    // total residual and energy functional; the increments are taken as they
    // are
    void
    evaluate_staggered_iterate(StaggeredIterate &iterate);

    // returns false if the accelerated state is rejected (residual increased
    // or, with "Reject reversing Anderson step", step against the plain
    // increment); the caller then restores the unaccelerated state
    bool
    anderson_acceleration_step(StaggeredIterate &iterate);

    // returns the number of Newton iterations of its d-solve
    unsigned int
    over_relaxation_step(StaggeredIterate  &iterate,
                         const unsigned int iter_stagger);

    // parts of run() (solver_run.cc)
    struct LineSearchCounts
    {
      unsigned int damped_newton_steps_u;
      unsigned int step_halvings_u;
      unsigned int damped_newton_steps_d;
      unsigned int step_halvings_d;
    };

    LineSearchCounts
    line_search_counts() const;

    // the staggered loop, with adaptive refinement once per refinement pass
    void
    solve_time_step(RunStatistics &statistics);

    // the staggered loop on the current mesh; throws if it does not converge
    void
    solve_staggered_loop(RunStatistics          &statistics,
                         const LineSearchCounts &counts_before);

    // one u-d pass with the evaluation and its log row; returns the Newton
    // iterations of the u- and d-solves
    std::pair<unsigned int, unsigned int>
    staggered_iteration(StaggeredIterate  &iterate,
                        const unsigned int iter_stagger);

    // convergence test ("Convergence criterion"); logs the angle of the
    // energy criterion
    bool
    staggered_converged(StaggeredIterate  &iterate,
                        const unsigned int iter_stagger);

    void
    log_converged_step(const StaggeredIterate &iterate,
                       const unsigned int      iter_stagger,
                       const LineSearchCounts &counts_before);

    // switching between Anderson acceleration and over-relaxation (from the
    // second staggered iteration on, while the acceleration is not
    // suspended)
    void
    accelerate_or_relax(StaggeredIterate  &iterate,
                        const unsigned int iter_stagger,
                        const unsigned int newton_itrs_u,
                        const unsigned int newton_itrs_d);

    // history field, output, energies, reaction force, history files,
    // checkpoint and legend after a converged time step
    void
    finish_time_step(const RunStatistics &statistics);

    void
    print_summary(const RunStatistics &statistics);
  }; // class PhaseFieldSplitSolve
} // namespace PhaseField

#endif // PHASEFIELD_PHASEFIELDSPLITSOLVE_H
