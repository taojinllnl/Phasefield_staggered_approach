/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver: the u and d sub-steps, linear solves, Newton methods and
// line searches for u and d, phase-field bounds

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::update_history_field_step()
  {
    for (const auto &cell : m_triangulation.active_cell_iterators())
      {
        std::vector<std::shared_ptr<PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell);
        Assert(lqph.size() == m_n_q_points, ExcInternalError());

        for (unsigned int q_point = 0; q_point < m_n_q_points; ++q_point)
          {
            lqph[q_point]->update_history_variable();
          }
      }
  }

  template <int dim>
  unsigned int
  PhaseFieldSplitSolve<dim>::displacement_step(unsigned int itr_stagger)
  {
    // whole u-subproblem (Newton loop with assembly, solve, line search and
    // quadrature point updates); overlaps the inner sections
    TimerOutput::Scope timer_section(m_timer, "Subproblem u: total");

    Vector<double> solution_delta_u(m_dof_handler_u.n_dofs());
    solution_delta_u = 0.0;
    unsigned int newton_itrs_required =
      solve_nonlinear_newton_u(solution_delta_u, itr_stagger);
    m_solution_u += solution_delta_u;
    return newton_itrs_required;
  }

  template <int dim>
  unsigned int
  PhaseFieldSplitSolve<dim>::phasefield_step(unsigned int itr_stagger)
  {
    // whole d-subproblem (Newton loop with assembly, solve and quadrature
    // point updates); overlaps the inner sections
    TimerOutput::Scope timer_section(m_timer, "Subproblem d: total");

    Vector<double> solution_delta_d(m_dof_handler_d.n_dofs());
    solution_delta_d = 0.0;
    unsigned int newton_itrs_required =
      solve_nonlinear_newton_d(solution_delta_d, itr_stagger);
    m_solution_d += solution_delta_d;
    return newton_itrs_required;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::solve_with_cg(const SparseMatrix<double> &matrix,
                                           Vector<double>             &solution,
                                           const Vector<double> &rhs) const
  {
    // relative tolerance: independent of the magnitude of the right-hand side
    // (with a tiny absolute floor as a guard)
    SolverControl solver_control(1e6, std::max(1e-10 * rhs.l2_norm(), 1e-30));
    SolverCG<Vector<double>> cg(solver_control);

    switch (m_parameters.m_cg_preconditioner)
      {
        case CGPreconditioner::jacobi:
          {
            PreconditionJacobi<SparseMatrix<double>> preconditioner;
            preconditioner.initialize(matrix);
            cg.solve(matrix, solution, rhs, preconditioner);
            return;
          }
        case CGPreconditioner::ssor:
          {
            PreconditionSSOR<SparseMatrix<double>> preconditioner;
            preconditioner.initialize(
              matrix,
              PreconditionSSOR<SparseMatrix<double>>::AdditionalData(
                m_parameters.m_ssor_relaxation));
            cg.solve(matrix, solution, rhs, preconditioner);
            return;
          }
      }
    AssertThrow(false, ExcInternalError());
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::solve_linear_system_u(
    Vector<double> &newton_update_u)
  {
    TimerOutput::Scope timer_section(m_timer,
                                     "Subproblem u: solve linear system");

    if (m_parameters.m_type_linear_solver == LinearSolverType::direct)
      {
        m_direct_solver_u.factorize(m_tangent_matrix_u);
        m_direct_solver_u.solve(newton_update_u, m_system_rhs_u);
      }
    else if (m_parameters.m_type_linear_solver == LinearSolverType::CG)
      {
        solve_with_cg(m_tangent_matrix_u, newton_update_u, m_system_rhs_u);
      }
    else
      {
        AssertThrow(false,
                    ExcMessage("Selected linear solver not implemented "
                               "for the displacement subproblem!"));
      }

    m_constraints_u.distribute(newton_update_u);
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::solve_linear_system_d(
    Vector<double> &newton_update_d)
  {
    TimerOutput::Scope timer_section(m_timer,
                                     "Subproblem d: solve linear system");

    if (m_parameters.m_type_linear_solver == LinearSolverType::direct)
      {
        m_direct_solver_d.factorize(m_tangent_matrix_d);
        m_direct_solver_d.solve(newton_update_d, m_system_rhs_d);
      }
    else if (m_parameters.m_type_linear_solver == LinearSolverType::CG)
      {
        solve_with_cg(m_tangent_matrix_d, newton_update_d, m_system_rhs_d);
      }
    else
      {
        AssertThrow(false,
                    ExcMessage("Selected linear solver not implemented for "
                               "the phase-field subproblem!"));
      }

    m_constraints_d.distribute(newton_update_d);
  }

  template <int dim>
  unsigned int
  PhaseFieldSplitSolve<dim>::solve_nonlinear_newton_u(
    Vector<double> &solution_delta_u,
    unsigned int    iter_stagger)
  {
    Vector<double> newton_update_u(m_dof_handler_u.n_dofs());
    newton_update_u = 0.0;

    double error_update_u_l2   = 0.0;
    double error_residual_u_l2 = 0.0;

    // It is IMPORTANT that newton_iteration at 0 (not 1), since
    // it has an implication on the boundary conditions
    // see make_constraints_u() and
    // make_constraints_d() for details
    unsigned int newton_iteration = 0;
    for (; newton_iteration <= m_parameters.m_max_iterations_u;
         ++newton_iteration)
      {
        make_constraints_u(newton_iteration, iter_stagger);
        assemble_system_u();

        Vector<double> error_res_u(m_dof_handler_u.n_dofs());

        for (unsigned int i = 0; i < m_dof_handler_u.n_dofs(); ++i)
          if (!m_constraints_u.is_constrained(i))
            error_res_u(i) = m_system_rhs_u(i);

        error_residual_u_l2 = error_res_u.l2_norm();

        if ((newton_iteration > 0 &&
             error_residual_u_l2 <= m_parameters.m_tol_u_newton
             //&& error_update_u_l2 <= 1.0e-9
             ) ||
            (newton_iteration == m_parameters.m_max_iterations_u))
          {
            if (m_parameters.m_output_iteration_history)
              log_newton_columns(newton_iteration,
                                 error_residual_u_l2,
                                 error_update_u_l2);
            break;
          }

        // zero initial guess for iterative solvers (r_0 = rhs), so that the
        // relative CG tolerance is the inexact-Newton criterion
        newton_update_u = 0.0;
        solve_linear_system_u(newton_update_u);

        Vector<double> error_u(m_dof_handler_u.n_dofs());
        for (unsigned int i = 0; i < m_dof_handler_u.n_dofs(); ++i)
          if (!m_constraints_u.is_constrained(i))
            error_u(i) = newton_update_u(i);

        error_update_u_l2 = error_u.l2_norm();

        // In the first Newton iteration of the first staggered iteration
        // the update carries the increment of the Dirichlet BC, which must
        // be applied in full: no line search there.
        const bool line_search = m_parameters.m_line_search_u &&
                                 !(iter_stagger == 1 && newton_iteration == 0);

        if (line_search)
          {
            // updates solution_delta_u and the QP data
            const double step_length = line_search_newton_u(solution_delta_u,
                                                            newton_update_u,
                                                            iter_stagger);
            error_update_u_l2 *= step_length;
          }
        else
          {
            solution_delta_u += newton_update_u;

            Vector<double> solution_delta_d(m_dof_handler_d.n_dofs());
            solution_delta_d = 0.0;
            update_qph_incremental(solution_delta_u, solution_delta_d);
          }
      }

    // AssertThrow(
    //     newton_iteration < m_parameters.m_max_iterations_u,
    //     ExcMessage("No convergence in nonlinear solver for
    //     U-subproblem!"));

    return newton_iteration;
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::line_search_newton_d(
    Vector<double>       &solution_delta_d,
    const Vector<double> &newton_update_d,
    const Vector<double> &minus_residual_d,
    const unsigned int    iter_stagger)
  {
    // Backtracking line search for the d-Newton along the projected path
    //   d(a) = P(d + a du),   P = project_phasefield_onto_bounds,
    // so every trial and the accepted iterate are within the bounds (also at
    // the hanging nodes and the QPs). Merit function: E_d of
    // calculate_energy_d with H frozen at the start, whose derivative there
    // is the d residual R. Projected Armijo condition:
    //   E_d(d(a)) - E_d(d) <= -c s(a),   s(a) = -R . (d(a) - d) > 0,
    // summed over the unconstrained DoFs, with -R saved before the active set
    // modified the right-hand side. Full step without the test if s(1) <= 0
    // (no descent along the projected path, e.g. with an indefinite exact
    // tangent; counted) or below the round-off guard. Requires the QP data
    // to be at d.
    const double       armijo_c         = 1.0e-4;
    const unsigned int max_halvings     = 8;
    const double       roundoff_guard_c = 1.0e-10;

    Vector<double> solution_delta_u(m_dof_handler_u.n_dofs());
    solution_delta_u = 0.0;

    // projected trial increment for the step length a; the counter of
    // hanging-node corrections in the projection keeps only the accepted
    // trial
    const unsigned int hanging_count_0     = m_n_hanging_dofs_out_of_bounds_d;
    unsigned int       hanging_count_trial = 0;
    auto               projected_trial     = [&](const double a) {
      Vector<double> phasefield = m_solution_d;
      phasefield += solution_delta_d;
      phasefield.add(a, newton_update_d);
      project_phasefield_onto_bounds(phasefield);
      phasefield -= m_solution_d;
      hanging_count_trial = m_n_hanging_dofs_out_of_bounds_d - hanging_count_0;
      m_n_hanging_dofs_out_of_bounds_d = hanging_count_0;
      return phasefield;
    };

    // s = -R . (trial - current) over the unconstrained DoFs
    auto slope_to = [&](const Vector<double> &trial_delta_d) {
      double slope = 0.0;
      for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
        if (!m_constraints_d.is_constrained(i))
          slope +=
            minus_residual_d(i) * (trial_delta_d(i) - solution_delta_d(i));
      return slope;
    };

    // H frozen at the start of the line search (see calculate_energy_d)
    const std::vector<double> driving_force = crack_driving_force_at_qps();

    const double energy_0 = calculate_energy_d(driving_force);
    AssertThrow(std::isfinite(energy_0),
                ExcMessage("Line search (d): the phase-field energy at the "
                           "current state is not finite."));

    Vector<double> trial_delta_d = projected_trial(1.0);
    const double   slope_full    = slope_to(trial_delta_d);

    double       step_length = 1.0;
    unsigned int n_halvings  = 0;
    if (slope_full <= 0.0 ||
        slope_full < roundoff_guard_c * std::max(std::fabs(energy_0), 1e-300))
      {
        // (s = 0: du = 0 or no change after the projection, nothing to do)
        if (slope_full < 0.0)
          ++m_n_line_search_skipped_d;
        update_qph_incremental(solution_delta_u, trial_delta_d);
      }
    else
      for (;; ++n_halvings)
        {
          update_qph_incremental(solution_delta_u, trial_delta_d);
          const double energy_change =
            calculate_energy_d(driving_force) - energy_0;

          // (a NaN energy fails the test and leads to another halving)
          if (energy_change <= -armijo_c * slope_to(trial_delta_d))
            break;

          if (n_halvings == max_halvings)
            {
              std::ostringstream message;
              message << "Line search (d), time step " << m_time.get_timestep()
                      << ", staggered iteration " << iter_stagger
                      << ": no Armijo decrease after " << max_halvings
                      << " halvings";
              if (std::isfinite(energy_change))
                message << ", step " << step_length << " accepted.";
              else
                {
                  // no finite trial: keep d (step 0), restore its QP data
                  message << ", energy not finite, step 0 (d kept).";
                  step_length         = 0.0;
                  trial_delta_d       = solution_delta_d;
                  hanging_count_trial = 0;
                  update_qph_incremental(solution_delta_u, trial_delta_d);
                }
              m_line_search_messages_d.push_back(message.str());
              break;
            }

          step_length *= 0.5;
          trial_delta_d = projected_trial(step_length);
        }

    solution_delta_d = trial_delta_d; // QP data are already at this state
    m_n_hanging_dofs_out_of_bounds_d += hanging_count_trial;
    if (n_halvings > 0)
      {
        ++m_n_damped_newton_steps_d;
        m_n_step_halvings_d += n_halvings;
      }
    return step_length;
  }

  template <int dim>
  unsigned int
  PhaseFieldSplitSolve<dim>::solve_nonlinear_newton_d(
    Vector<double> &solution_delta_d,
    unsigned int    iter_stagger)
  {
    Vector<double> newton_update_d(m_dof_handler_d.n_dofs());
    newton_update_d = 0.0;

    double error_update_d_l2   = 0.0;
    double error_residual_d_l2 = 0.0;

    // Optional lower bound d >= d_lower (active-set Newton). In each Newton
    // iteration, the DoFs where the bound is active are fixed at the bound
    // for the linear solve: the DoFs that violate the bound, and the DoFs at
    // the bound whose residual pushes d below it. The residual is checked on
    // the inactive DoFs only, and convergence also requires no violation.
    // Optional upper bound d <= 1, treated the same way.
    Vector<double> lower_bound;
    const bool     has_lower = get_phasefield_lower_bound(lower_bound);
    const bool     has_upper = has_phasefield_upper_bound();
    const bool     bounded   = has_lower || has_upper;
    // tolerance for "d is at the bound"
    const double bound_tol = 1.0e-10;

    // It is IMPORTANT that newton_iteration at 0 (not 1), since
    // it has an implication on the boundary conditions
    // see make_constraints_u() and
    // make_constraints_d() for details
    unsigned int newton_iteration = 0;
    for (; newton_iteration <= m_parameters.m_max_iterations_d;
         ++newton_iteration)
      {
        make_constraints_d(newton_iteration, iter_stagger);
        assemble_system_d();

        // active set: DoF -> Newton update that puts d at the bound.
        // m_system_rhs_d is -dE/dd: < 0 means the residual pushes d down.
        std::map<types::global_dof_index, double> active_set;
        unsigned int                              n_violated = 0;
        if (bounded)
          for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
            {
              if (m_constraints_d.is_constrained(i))
                continue;
              const double d_i = m_solution_d(i) + solution_delta_d(i);
              if (has_lower)
                {
                  if (d_i < lower_bound(i) - bound_tol)
                    {
                      active_set[i] = lower_bound(i) - d_i;
                      ++n_violated;
                      continue;
                    }
                  else if (d_i <= lower_bound(i) + bound_tol &&
                           m_system_rhs_d(i) < 0.0)
                    {
                      active_set[i] = lower_bound(i) - d_i;
                      continue;
                    }
                }
              if (has_upper)
                {
                  // > 0 means the residual pushes d up
                  if (d_i > 1.0 + bound_tol)
                    {
                      active_set[i] = 1.0 - d_i;
                      ++n_violated;
                    }
                  else if (d_i >= 1.0 - bound_tol && m_system_rhs_d(i) > 0.0)
                    active_set[i] = 1.0 - d_i;
                }
            }

        Vector<double> error_res_d(m_dof_handler_d.n_dofs());

        for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
          if (!m_constraints_d.is_constrained(i) && active_set.count(i) == 0)
            error_res_d(i) = m_system_rhs_d(i);

        error_residual_d_l2 = error_res_d.l2_norm();

        if ((newton_iteration > 0 &&
             error_residual_d_l2 <= m_parameters.m_tol_d_newton &&
             n_violated == 0
             //&& error_update_u_l2 <= 1.0e-9
             ) ||
            (newton_iteration == m_parameters.m_max_iterations_d))
          {
            if (m_parameters.m_output_iteration_history)
              log_newton_columns(newton_iteration,
                                 error_residual_d_l2,
                                 error_update_d_l2);
            break;
          }

        // zero initial guess for iterative solvers (r_0 = rhs), so that the
        // relative CG tolerance is the inexact-Newton criterion
        newton_update_d = 0.0;

        // -R before the active set modifies the right-hand side (line search)
        Vector<double> minus_residual_d;
        if (m_parameters.m_line_search_d)
          minus_residual_d = m_system_rhs_d;

        // fix the active DoFs at the bound; eliminating the columns too keeps
        // the matrix symmetric (Cholesky)
        if (!active_set.empty())
          MatrixTools::apply_boundary_values(active_set,
                                             m_tangent_matrix_d,
                                             newton_update_d,
                                             m_system_rhs_d,
                                             /*eliminate_columns=*/true);

        solve_linear_system_d(newton_update_d);

        Vector<double> error_d(m_dof_handler_d.n_dofs());
        for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
          if (!m_constraints_d.is_constrained(i))
            error_d(i) = newton_update_d(i);

        error_update_d_l2 = error_d.l2_norm();

        if (m_parameters.m_line_search_d)
          {
            // updates solution_delta_d (projected) and the QP data
            const double step_length = line_search_newton_d(solution_delta_d,
                                                            newton_update_d,
                                                            minus_residual_d,
                                                            iter_stagger);
            error_update_d_l2 *= step_length;
            continue;
          }

        solution_delta_d += newton_update_d;

        // Projected Newton: a full Newton step may take inactive DoFs below
        // the bound. Project them back before the QP data (and in the next
        // iteration the residual and tangent) are evaluated, so that these
        // are never evaluated at an infeasible d. For the rational
        // degradation function of PFCZM, g(d) has a pole at a small negative
        // d, so an infeasible iterate can make the tangent indefinite.
        if (bounded)
          {
            Vector<double> phasefield = m_solution_d;
            phasefield += solution_delta_d;
            project_phasefield_onto_bounds(phasefield);
            solution_delta_d = phasefield;
            solution_delta_d -= m_solution_d;
          }

        Vector<double> solution_delta_u(m_dof_handler_u.n_dofs());
        solution_delta_u = 0.0;
        update_qph_incremental(solution_delta_u, solution_delta_d);
      }

    // AssertThrow(
    //     newton_iteration < m_parameters.m_max_iterations_d,
    //     ExcMessage("No convergence in nonlinear solver for
    //     d-subproblem!"));

    return newton_iteration;
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::get_phasefield_lower_bound(
    Vector<double> &lower_bound) const
  {
    switch (m_parameters.m_phasefield_lower_bound)
      {
        case PhasefieldLowerBound::zero:
          lower_bound.reinit(m_dof_handler_d.n_dofs());
          return true;
        case PhasefieldLowerBound::previous_step:
          // the converged phase field of the previous time step (transferred
          // to the new mesh after adaptive refinement)
          lower_bound = m_solution_previous_d;
          return true;
        case PhasefieldLowerBound::none:
          return false;
      }
    AssertThrow(false, ExcInternalError());
    return false;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::project_phasefield_onto_bounds(
    Vector<double> &phasefield) const
  {
    Vector<double> lower_bound;
    const bool     has_lower = get_phasefield_lower_bound(lower_bound);
    const bool     has_upper = has_phasefield_upper_bound();
    if (!has_lower && !has_upper)
      return;

    for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
      if (!m_constraints_d.is_constrained(i))
        {
          if (has_lower)
            phasefield(i) = std::max(phasefield(i), lower_bound(i));
          if (has_upper)
            phasefield(i) = std::min(phasefield(i), 1.0);
        }

    // Hanging-node DoFs are constrained, so they are not projected above.
    // After the projection of their master DoFs they no longer satisfy the
    // hanging-node constraints and keep the unprojected value, which can be
    // far outside the bounds after a large Newton update. Re-impose the
    // constraints: for Q1 the weights are >= 0 and sum to 1, so a hanging
    // DoF lies between the (projected) values of its masters.
    const double bound_tol = 1.0e-10;
    for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
      if (m_hanging_node_constraints_d.is_constrained(i) &&
          ((has_lower && phasefield(i) < lower_bound(i) - bound_tol) ||
           (has_upper && phasefield(i) > 1.0 + bound_tol)))
        ++m_n_hanging_dofs_out_of_bounds_d;
    m_hanging_node_constraints_d.distribute(phasefield);
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::has_phasefield_upper_bound() const
  {
    return m_parameters.m_phasefield_upper_bound == PhasefieldUpperBound::one;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::limit_accelerated_phasefield(
    Vector<double>       &accelerated,
    const Vector<double> &unaccelerated)
  {
    // only with a lower bound, so that "none" reproduces older results;
    // with the upper bound enforced, the projection onto the bounds does it
    if (m_parameters.m_phasefield_lower_bound == PhasefieldLowerBound::none ||
        has_phasefield_upper_bound())
      return;

    // Above d = 1 the PFCZM degradation function grows again, and near
    // d ~ 2 its denominator changes sign (second pole of g). An extrapolated
    // d > 1 made the u-tangent indefinite and the next d-Newton diverge.
    for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
      if (!m_constraints_d.is_constrained(i) && accelerated(i) > 1.0)
        {
          accelerated(i) = std::min(accelerated(i), unaccelerated(i));
          ++m_n_upper_limited_dofs_d;
        }
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::use_current_crack_driving_force() const
  {
    return m_parameters.m_phasefield_lower_bound ==
           PhasefieldLowerBound::previous_step;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::zero_phasefield_residual_at_active_bound(
    Vector<double> &rhs) const
  {
    Vector<double> lower_bound;
    const bool     has_lower = get_phasefield_lower_bound(lower_bound);
    const bool     has_upper = has_phasefield_upper_bound();
    if (!has_lower && !has_upper)
      return;

    // same tolerance as in solve_nonlinear_newton_d
    const double bound_tol = 1.0e-10;
    for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
      if (!m_constraints_d.is_constrained(i))
        {
          // at the lower bound and pushed below it
          if (has_lower && m_solution_d(i) <= lower_bound(i) + bound_tol &&
              rhs(i) < 0.0)
            rhs(i) = 0.0;
          // at the upper bound and pushed above it
          if (has_upper && m_solution_d(i) >= 1.0 - bound_tol && rhs(i) > 0.0)
            rhs(i) = 0.0;
        }
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::line_search_newton_u(
    Vector<double>       &solution_delta_u,
    const Vector<double> &newton_update_u,
    const unsigned int    iter_stagger)
  {
    // Backtracking line search for the u-Newton with the energy as merit
    // function. With d and C fixed, the u-subproblem minimizes
    //   Pi(u) = int psi(eps(u), d) dx - W_ext(u),
    // which is convex in u (spectral split) but not twice differentiable
    // where principal strains change sign; plain Newton can cycle there.
    // Armijo condition:
    //   Pi(u + a du) - Pi(u) <= -c a s,   s = -R . du = rhs . du > 0.
    // Requires the QP data to be at u (true after assemble_system_u) and
    // m_system_rhs_u = -R at u.
    const double       armijo_c         = 1.0e-4;
    const unsigned int max_halvings     = 8;
    const double       roundoff_guard_c = 1.0e-10;

    double slope = 0.0;
    for (unsigned int i = 0; i < m_dof_handler_u.n_dofs(); ++i)
      if (!m_constraints_u.is_constrained(i))
        slope += m_system_rhs_u(i) * newton_update_u(i);

    const double strain_energy_0 =
      calculate_total_strain_energy_and_crack_energy_dissipation().first;
    AssertThrow(std::isfinite(strain_energy_0) && std::isfinite(slope),
                ExcMessage("Line search (u): the strain energy or the "
                           "directional derivative at the current state is "
                           "not finite."));

    Vector<double> solution_delta_d(m_dof_handler_d.n_dofs());
    solution_delta_d = 0.0;
    Vector<double> trial_delta_u(solution_delta_u);
    trial_delta_u += newton_update_u;

    // Full step without the energy test if
    // - du is not a descent direction (tangent not positive definite, e.g.
    //   after the LU fallback): backtracking would not help;
    // - round-off guard: the predicted energy decrease is too small to be
    //   resolved by the energy sums (relative rounding ~1e-15), as close to
    //   convergence; there the full Newton step is right anyway.
    if (slope <= 0.0 ||
        slope < roundoff_guard_c * std::max(std::fabs(strain_energy_0), 1e-300))
      {
        solution_delta_u = trial_delta_u;
        update_qph_incremental(solution_delta_u, solution_delta_d);
        return 1.0;
      }

    // the external work is linear in u
    const double external_work_du = calculate_external_work_u(newton_update_u);

    double       step_length = 1.0;
    unsigned int n_halvings  = 0;
    for (;; ++n_halvings)
      {
        trial_delta_u = solution_delta_u;
        trial_delta_u.add(step_length, newton_update_u);
        update_qph_incremental(trial_delta_u, solution_delta_d);

        const double strain_energy =
          calculate_total_strain_energy_and_crack_energy_dissipation().first;
        const double energy_change =
          strain_energy - strain_energy_0 - step_length * external_work_du;

        // (a NaN energy fails the test and leads to another halving)
        if (energy_change <= -armijo_c * step_length * slope)
          break;

        if (n_halvings == max_halvings)
          {
            std::ostringstream message;
            message << "Line search (u), time step " << m_time.get_timestep()
                    << ", staggered iteration " << iter_stagger
                    << ": no Armijo decrease after " << max_halvings
                    << " halvings";
            if (std::isfinite(energy_change))
              {
                // accept the smallest step anyway: stays close to u, and
                // the capped Newton loop goes on from there
                message << ", step " << step_length << " accepted.";
              }
            else
              {
                // no finite trial: keep u (step 0) and restore its QP data
                message << ", energy not finite, step 0 (u kept).";
                step_length   = 0.0;
                trial_delta_u = solution_delta_u;
                update_qph_incremental(trial_delta_u, solution_delta_d);
              }
            m_line_search_messages_u.push_back(message.str());
            break;
          }

        step_length *= 0.5;
      }

    solution_delta_u = trial_delta_u; // QP data are already at this state
    if (n_halvings > 0)
      {
        ++m_n_damped_newton_steps_u;
        m_n_step_halvings_u += n_halvings;
      }
    return step_length;
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
