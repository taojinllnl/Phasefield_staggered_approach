/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver: Anderson acceleration and over-relaxation of the staggered
// iteration

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  void
  constrained_least_square(const std::list<Vector<double>> &delta_u_vector_list,
                           const std::list<Vector<double>> &delta_d_vector_list,
                           Vector<double>                  &alpha)
  {
    unsigned int matrix_size = delta_u_vector_list.size();

    // F^T F is symmetric
    FullMatrix<double> FtF_matrix(matrix_size);

    const auto itr_delta_u_begin = delta_u_vector_list.begin();
    const auto itr_delta_d_begin = delta_d_vector_list.begin();

    // regularization
    // The determinant of FtF_matrix is typically quite small
    // because all the columns are incremental solution vectors.
    // We should scale the FtF_matrix
    const double scale =
      delta_u_vector_list.back() * delta_u_vector_list.back() +
      delta_d_vector_list.back() * delta_d_vector_list.back();

    const double reg = 0.0e-9;
    for (unsigned int i = 0; i < matrix_size; ++i)
      {
        for (unsigned int j = 0; j <= i; ++j)
          {
            FtF_matrix(i, j) = (*std::next(itr_delta_u_begin, i)) *
                                 (*std::next(itr_delta_u_begin, j)) +
                               (*std::next(itr_delta_d_begin, i)) *
                                 (*std::next(itr_delta_d_begin, j));

            FtF_matrix(i, j) /= scale;

            FtF_matrix(j, i) = FtF_matrix(i, j);
          }
        FtF_matrix(i, i) += reg;
      }

    // std::cout << "Determinant = " << FtF_matrix.determinant() << std::endl;

    FullMatrix<double> FtF_matrix_inv(matrix_size);
    FtF_matrix_inv.invert(FtF_matrix);

    Vector<double> ones(matrix_size);
    ones = 0;
    ones.add(1.0);

    FtF_matrix_inv.vmult(alpha, ones, false);

    const double sum_alpha = ones * alpha;

    alpha /= sum_alpha;
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::anderson_acceleration_step(
    StaggeredIterate &iterate)
  {
    std::list<Vector<double>> &delta_u_vector_list = iterate.delta_u_list;
    std::list<Vector<double>> &delta_d_vector_list = iterate.delta_d_list;
    std::list<Vector<double>> &u_vector_list       = iterate.u_list;
    std::list<Vector<double>> &d_vector_list       = iterate.d_list;
    Vector<double>            &solution_displacement_diff = iterate.u_diff;
    Vector<double>            &solution_phasefield_diff   = iterate.d_diff;
    Vector<double>       &solution_displacement_anderson  = iterate.u_anderson;
    Vector<double>       &solution_phasefield_anderson    = iterate.d_anderson;
    const Vector<double> &solution_displacement_prev_iter = iterate.u_prev_iter;
    const Vector<double> &solution_phasefield_prev_iter   = iterate.d_prev_iter;

    const double before_acceleration_residual = iterate.total_residual_l2;

    solution_displacement_diff = m_solution_u - solution_displacement_prev_iter;
    solution_phasefield_diff   = m_solution_d - solution_phasefield_prev_iter;

    delta_u_vector_list.push_back(solution_displacement_diff);
    delta_d_vector_list.push_back(solution_phasefield_diff);

    bool print_anderson_step = false;
    bool reversing           = false;

    if (delta_u_vector_list.size() > 1)
      {
        print_anderson_step = true;

        Vector<double> alpha_vector(delta_u_vector_list.size());

        constrained_least_square(delta_u_vector_list,
                                 delta_d_vector_list,
                                 alpha_vector);

        solution_displacement_anderson = 0;
        solution_phasefield_anderson   = 0;

        const auto itr_u_begin = u_vector_list.begin();
        const auto itr_d_begin = d_vector_list.begin();

        const unsigned int alpha_size = alpha_vector.size();

        for (unsigned int i = 0; i < alpha_size - 1; ++i)
          {
            solution_displacement_anderson +=
              alpha_vector(i) * (*std::next(itr_u_begin, i));
            solution_phasefield_anderson +=
              alpha_vector(i) * (*std::next(itr_d_begin, i));
          }
        solution_displacement_anderson +=
          alpha_vector(alpha_size - 1) * m_solution_u;
        solution_phasefield_anderson +=
          alpha_vector(alpha_size - 1) * m_solution_d;

        // Anderson step (accelerated minus plain iterate) against the plain
        // staggered increment of this iteration (still in the *_diff
        // vectors), over u and d. d is compared after the limiting and
        // projection.
        const Vector<double> phasefield_plain   = m_solution_d;
        double               step_dot_increment = 0.0;
        for (unsigned int i = 0; i < m_dof_handler_u.n_dofs(); ++i)
          step_dot_increment +=
            (solution_displacement_anderson(i) - m_solution_u(i)) *
            solution_displacement_diff(i);

        m_solution_u = solution_displacement_anderson;
        // the extrapolation may push d above 1 (m_solution_d is still the
        // unaccelerated iterate here) or below its lower bound
        limit_accelerated_phasefield(solution_phasefield_anderson,
                                     m_solution_d);
        m_solution_d = solution_phasefield_anderson;
        project_phasefield_onto_bounds(m_solution_d);

        for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
          step_dot_increment += (m_solution_d(i) - phasefield_plain(i)) *
                                solution_phasefield_diff(i);
        reversing = m_parameters.m_reject_reversing_anderson_step &&
                    step_dot_increment < 0.0;

        solution_displacement_diff =
          m_solution_u - solution_displacement_prev_iter;
        solution_phasefield_diff = m_solution_d - solution_phasefield_prev_iter;

        // Since the solutions changed, the increments also change
        delta_u_vector_list.pop_back();
        delta_d_vector_list.pop_back();
        delta_u_vector_list.push_back(solution_displacement_diff);
        delta_d_vector_list.push_back(solution_phasefield_diff);

        Vector<double> temp_solution_delta_displacement(
          m_dof_handler_u.n_dofs());
        temp_solution_delta_displacement = 0.0;
        Vector<double> temp_solution_delta_phasefield(m_dof_handler_d.n_dofs());
        temp_solution_delta_phasefield = 0.0;
        update_qph_incremental(temp_solution_delta_displacement,
                               temp_solution_delta_phasefield);

        evaluate_staggered_iterate(iterate);
      } // if (delta_u_vector_list.size() > 1 )

    u_vector_list.push_back(m_solution_u);
    d_vector_list.push_back(m_solution_d);

    // The list is over-flow, we need to remove the oldest items
    if (delta_u_vector_list.size() > m_parameters.m_anderson_depth)
      {
        delta_u_vector_list.pop_front();
        delta_d_vector_list.pop_front();
        u_vector_list.pop_front();
        d_vector_list.pop_front();
      }

    const bool accepted =
      !print_anderson_step ||
      (iterate.total_residual_l2 <= before_acceleration_residual && !reversing);
    if (!accepted)
      {
        // counted as reversing only if the residual test alone would have
        // accepted it (the cases the new test adds)
        if (iterate.total_residual_l2 > before_acceleration_residual)
          ++m_n_anderson_rejected_residual;
        else
          ++m_n_anderson_rejected_reversing;
      }

    if (m_parameters.m_output_iteration_history && print_anderson_step)
      {
        log_row_label(accepted ? "AA" : "AA rej");
        log_newton_blank();
        log_newton_blank();
        log_staggered_columns(iterate.u_residual_l2,
                              iterate.d_residual_l2,
                              iterate.u_inc_l2,
                              iterate.d_inc_l2,
                              iterate.energy_functional);
      }

    return accepted;
  }

  template <int dim>
  unsigned int
  PhaseFieldSplitSolve<dim>::over_relaxation_step(
    StaggeredIterate  &iterate,
    const unsigned int iter_stagger)
  {
    Vector<double>       &solution_displacement_diff = iterate.u_diff;
    Vector<double>       &solution_phasefield_diff   = iterate.d_diff;
    unsigned int         &linear_solve_needed        = iterate.linear_solves;
    const Vector<double> &solution_displacement_prev_iter = iterate.u_prev_iter;
    const Vector<double> &solution_phasefield_prev_iter   = iterate.d_prev_iter;

    solution_displacement_diff = m_solution_u - solution_displacement_prev_iter;
    // Relaxation
    solution_displacement_diff *= m_parameters.m_over_relaxation_omega;

    // Recover the solution at the beginning of the iteration
    m_solution_u = solution_displacement_prev_iter;
    m_solution_d = solution_phasefield_prev_iter;

    Vector<double> temp_solution_delta_displacement(m_dof_handler_u.n_dofs());
    temp_solution_delta_displacement = 0.0;
    Vector<double> temp_solution_delta_phasefield(m_dof_handler_d.n_dofs());
    temp_solution_delta_phasefield = 0.0;

    update_qph_incremental(solution_displacement_diff,
                           temp_solution_delta_phasefield);

    m_solution_u += solution_displacement_diff;

    if (m_parameters.m_output_iteration_history)
      {
        // the d-Newton columns are written by the d-solve below
        log_row_label("OR");
        log_newton_blank();
      }

    // lastly, resolve the phase-field subproblem (a nonlinear problem)
    const unsigned int newton_itrs_d = phasefield_step(iter_stagger);
    linear_solve_needed += newton_itrs_d;
    solution_phasefield_diff = m_solution_d - solution_phasefield_prev_iter;
    // Relaxation
    solution_phasefield_diff *= m_parameters.m_over_relaxation_omega;

    const Vector<double> unrelaxed_phasefield = m_solution_d;
    m_solution_d                              = solution_phasefield_prev_iter;

    // the relaxation may push d above 1 or below its lower bound
    {
      Vector<double> relaxed_phasefield = m_solution_d;
      relaxed_phasefield += solution_phasefield_diff;
      limit_accelerated_phasefield(relaxed_phasefield, unrelaxed_phasefield);
      project_phasefield_onto_bounds(relaxed_phasefield);
      solution_phasefield_diff = relaxed_phasefield;
      solution_phasefield_diff -= m_solution_d;
    }

    update_qph_incremental(temp_solution_delta_displacement,
                           solution_phasefield_diff);

    m_solution_d += solution_phasefield_diff;

    evaluate_staggered_iterate(iterate);

    if (m_parameters.m_output_iteration_history)
      {
        log_staggered_columns(iterate.u_residual_l2,
                              iterate.d_residual_l2,
                              iterate.u_inc_l2,
                              iterate.d_inc_l2,
                              iterate.energy_functional);
      }

    return newton_itrs_d;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::evaluate_staggered_iterate(
    StaggeredIterate &iterate)
  {
    // calculate the displacement residual
    assemble_rhs_u();

    // calculate the phase-field residual
    assemble_rhs_d();

    for (unsigned int i = 0; i < m_dof_handler_d.n_dofs(); ++i)
      {
        if (m_constraints_d.is_constrained(i))
          {
            iterate.d_diff(i) = 0.0;
            m_system_rhs_d(i) = 0.0;
          }
      }
    iterate.d_inc_l2 = iterate.d_diff.l2_norm();
    zero_phasefield_residual_at_active_bound(m_system_rhs_d);
    iterate.d_residual_l2 = m_system_rhs_d.l2_norm();

    for (unsigned int i = 0; i < m_dof_handler_u.n_dofs(); ++i)
      {
        if (m_constraints_u.is_constrained(i))
          {
            iterate.u_diff(i) = 0.0;
            m_system_rhs_u(i) = 0.0;
          }
      }
    iterate.u_inc_l2      = iterate.u_diff.l2_norm();
    iterate.u_residual_l2 = m_system_rhs_u.l2_norm();

    iterate.total_residual_l2 =
      std::sqrt(iterate.u_residual_l2 * iterate.u_residual_l2 +
                iterate.d_residual_l2 * iterate.d_residual_l2);

    iterate.energy_functional = calculate_energy_functional();
  }

  template <int dim>
  typename PhaseFieldSplitSolve<dim>::StaggeredBackup
  PhaseFieldSplitSolve<dim>::save_iterate(const StaggeredIterate &iterate) const
  {
    return {m_solution_u,
            m_solution_d,
            iterate.total_residual_l2,
            iterate.energy_functional};
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::restore_iterate(const StaggeredBackup &backup,
                                             StaggeredIterate      &iterate)
  {
    m_solution_u = backup.u;
    m_solution_d = backup.d;
    // the QP data are still at the rejected state: bring them back to the
    // restored one (otherwise the next u-Newton starts from a stale residual
    // and tangent)
    Vector<double> zero_delta_u(m_dof_handler_u.n_dofs());
    Vector<double> zero_delta_d(m_dof_handler_d.n_dofs());
    update_qph_incremental(zero_delta_u, zero_delta_d);
    iterate.total_residual_l2 = backup.total_residual_l2;
    iterate.energy_functional = backup.energy_functional;
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
