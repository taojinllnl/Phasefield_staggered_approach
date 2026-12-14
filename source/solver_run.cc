/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver: the time loop with the staggered u-d iteration

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::run()
  {
    print_parameter_information();

    check_material_data();

    if (!m_parameters.m_vtu_output_directory.empty())
      std::filesystem::create_directories(m_parameters.m_vtu_output_directory);

    make_grid();

    setup_system();

    // for the summary at the end (per converged staggered loop; with
    // adaptive refinement one loop per refinement pass); continued from the
    // checkpoint on restart
    RunStatistics statistics;

    if (!m_parameters.m_restart_file.empty())
      {
        // continue after the time step that wrote the checkpoint (the
        // output of the initial state is skipped)
        read_checkpoint(statistics);
      }
    else
      output_results();

    while (m_time.current() < m_time.end() - m_time.get_delta_t() * 1.0e-6)
      {
        m_time.increment(m_parameters.m_time_table);

        m_logfile << std::endl
                  << "Time step " << m_time.get_timestep()
                  << ": t = " << std::scientific << std::setprecision(4)
                  << m_time.current() << ", dt = " << m_time.get_delta_t()
                  << std::endl;

        solve_time_step(statistics);

        finish_time_step(statistics);
      }

    print_summary(statistics);
  }

  template <int dim>
  typename PhaseFieldSplitSolve<dim>::LineSearchCounts
  PhaseFieldSplitSolve<dim>::line_search_counts() const
  {
    return {m_n_damped_newton_steps_u,
            m_n_step_halvings_u,
            m_n_damped_newton_steps_d,
            m_n_step_halvings_d};
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::solve_time_step(RunStatistics &statistics)
  {
    bool mesh_is_same = false;

    // line search statistics at the start of this time step
    const LineSearchCounts counts_before = line_search_counts();

    // solutions from the previous time step
    m_solution_previous_d = m_solution_d;
    m_solution_previous_u = m_solution_u;

    // local adaptive mesh refinement loop
    unsigned int adp_refine_iteration = 0;
    for (; adp_refine_iteration < m_parameters.m_max_adaptive_refine_times + 1;
         ++adp_refine_iteration)
      {
        if (m_parameters.m_refinement_strategy ==
            RefinementStrategy::adaptive_refine)
          m_logfile << "  Adaptive refinement " << adp_refine_iteration << ':'
                    << std::endl;

        solve_staggered_loop(statistics, counts_before);

        if (m_parameters.m_refinement_strategy ==
            RefinementStrategy::adaptive_refine)
          {
            if (adp_refine_iteration ==
                m_parameters.m_max_adaptive_refine_times)
              break;

            mesh_is_same = local_refine_and_solution_transfer();

            if (mesh_is_same)
              break;
          }
        else if (m_parameters.m_refinement_strategy ==
                 RefinementStrategy::pre_refine)
          {
            break;
          }
        else
          {
            AssertThrow(
              false,
              ExcMessage("Selected mesh refinement strategy not implemented!"));
          }
      } // ++adp_refine_iteration
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::solve_staggered_loop(
    RunStatistics          &statistics,
    const LineSearchCounts &counts_before)
  {
    StaggeredIterate iterate(m_dof_handler_u.n_dofs(),
                             m_dof_handler_d.n_dofs());

    if (m_parameters.m_output_iteration_history)
      print_conv_header();

    // The first iteration (iter_stagger = 1) should NOT participate
    // in either the relaxation or Anderson acceleration, since
    // this step contains the increment of the Dirichlet BC.
    // It is IMPORTANT that iter_stagger starts at 1 (not 0), since
    // it has an implication on the boundary conditions
    // see make_constraints_u()
    unsigned int iter_stagger = 1;

    for (; iter_stagger <= m_parameters.m_max_staggered_iteration;
         ++iter_stagger)
      {
        const auto [newton_itrs_u, newton_itrs_d] =
          staggered_iteration(iterate, iter_stagger);

        // We should check convergence before relaxation or
        // acceleration
        if (staggered_converged(iterate, iter_stagger))
          {
            if (m_parameters.m_output_iteration_history)
              print_conv_rule();

            statistics.total_outer_loop_iters += iter_stagger;
            statistics.total_linear_solves += iterate.linear_solves;
            if (iter_stagger > statistics.max_outer_loop_iters)
              {
                statistics.max_outer_loop_iters    = iter_stagger;
                statistics.max_outer_loop_timestep = m_time.get_timestep();
              }

            log_converged_step(iterate, iter_stagger, counts_before);
            break;
          }

        if (iter_stagger > 1 && !iterate.acceleration_suspended)
          accelerate_or_relax(iterate,
                              iter_stagger,
                              newton_itrs_u,
                              newton_itrs_d);

        iterate.total_residual_l2_previous = iterate.total_residual_l2;
        iterate.energy_functional_previous = iterate.energy_functional;
        iterate.u_prev_iter                = m_solution_u;
        iterate.d_prev_iter                = m_solution_d;
      } // for (; iter_stagger <= m_parameters.m_max_staggered_iteration;
        // ++iter_stagger)

    if (iter_stagger > m_parameters.m_max_staggered_iteration)
      {
        m_logfile << "  After " << m_parameters.m_max_staggered_iteration
                  << " iterations, "
                  << "no convergence is achieved in the u-d staggered approach."
                  << std::endl;
        AssertThrow(false,
                    ExcMessage(
                      "No convergence achieved in u-d staggered approach!"));
      }
  }

  template <int dim>
  std::pair<unsigned int, unsigned int>
  PhaseFieldSplitSolve<dim>::staggered_iteration(
    StaggeredIterate  &iterate,
    const unsigned int iter_stagger)
  {
    const unsigned int hanging_dofs_out_of_bounds_before =
      m_n_hanging_dofs_out_of_bounds_d;

    if (m_parameters.m_output_iteration_history)
      log_row_label(std::to_string(iter_stagger));

    // staggered approach: first, solve the mechanical subproblem (a
    // nonlinear problem)
    const unsigned int newton_itrs_u = displacement_step(iter_stagger);
    iterate.linear_solves += newton_itrs_u;

    // last, solve the phase-field subproblem (a nonlinear
    // problem)
    const unsigned int newton_itrs_d = phasefield_step(iter_stagger);
    iterate.linear_solves += newton_itrs_d;

    // calculate the displacement increment
    iterate.u_diff = m_solution_u - iterate.u_prev_iter;

    // calculate the phasefield increment
    iterate.d_diff = m_solution_d - iterate.d_prev_iter;

    // residuals, norms and energy
    evaluate_staggered_iterate(iterate);

    if (m_parameters.m_output_iteration_history)
      {
        log_staggered_columns(iterate.u_residual_l2,
                              iterate.d_residual_l2,
                              iterate.u_inc_l2,
                              iterate.d_inc_l2,
                              iterate.energy_functional);
      }

    for (const std::string &message : m_line_search_messages_u)
      log_message(message);
    m_line_search_messages_u.clear();
    for (const std::string &message : m_line_search_messages_d)
      log_message(message);
    m_line_search_messages_d.clear();

    if (m_n_hanging_dofs_out_of_bounds_d > hanging_dofs_out_of_bounds_before)
      log_message("Hanging-node d DoFs outside the bounds (constraints "
                  "re-imposed): " +
                  std::to_string(m_n_hanging_dofs_out_of_bounds_d -
                                 hanging_dofs_out_of_bounds_before));

    return {newton_itrs_u, newton_itrs_d};
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::staggered_converged(
    StaggeredIterate  &iterate,
    const unsigned int iter_stagger)
  {
    switch (m_parameters.m_convergence_criterion)
      {
        case ConvergenceCriterion::single_pass:
          return true;

        case ConvergenceCriterion::energy:
          {
            // angle (degrees) of the energy decrease of this iteration,
            // relative to the decrease since the first iteration
            if (iter_stagger == 1)
              {
                iterate.energy_functional_first = iterate.energy_functional;
                return false;
              }
            const double angle = std::atan((iterate.energy_functional_previous -
                                            iterate.energy_functional) /
                                           (iterate.energy_functional_first -
                                            iterate.energy_functional) *
                                           (iter_stagger - 1)) *
                                 45.0 / std::atan(1.0);
            if (m_parameters.m_output_iteration_history)
              log_message("Energy angle: " + number_text(angle) + " degrees");
            return angle > 0.0 && angle < 1.0;
          }

        case ConvergenceCriterion::residual:
        default:
          return (iter_stagger > 1) &&
                 (iterate.u_residual_l2 < m_parameters.m_tol_u_residual) &&
                 (iterate.d_residual_l2 < m_parameters.m_tol_d_residual) &&
                 (iterate.u_inc_l2 < m_parameters.m_tol_u_incr) &&
                 (iterate.d_inc_l2 < m_parameters.m_tol_d_incr);
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_converged_step(
    const StaggeredIterate &iterate,
    const unsigned int      iter_stagger,
    const LineSearchCounts &counts_before)
  {
    m_logfile << "  Converged after " << iter_stagger
              << " staggered iterations (" << iterate.linear_solves
              << " linear solves"
              << (m_parameters.m_convergence_criterion ==
                      ConvergenceCriterion::residual ?
                    std::string() :
                    ", " +
                      selection_name(m_parameters.m_convergence_criterion) +
                      " criterion")
              << ")" << std::endl
              << m_boundary_load_note;
    m_boundary_load_note.clear();
    // rows: 6 + 1 + 4 characters, then two values of width 9
    m_logfile << std::string(11, ' ') << std::setw(9) << "residual" << "  "
              << std::setw(9) << "increment" << std::endl
              << std::scientific << std::setprecision(3);
    for (const auto &[field, residual, increment] :
         {std::tuple<char, double, double>{'u',
                                           iterate.u_residual_l2,
                                           iterate.u_inc_l2},
          {'d', iterate.d_residual_l2, iterate.d_inc_l2}})
      m_logfile << "      " << field << "    " << std::setw(9) << residual
                << "  " << std::setw(9) << increment << std::endl;

    if (m_n_damped_newton_steps_u > counts_before.damped_newton_steps_u)
      m_logfile << "  Line search (u): "
                << m_n_damped_newton_steps_u -
                     counts_before.damped_newton_steps_u
                << " damped Newton steps, "
                << m_n_step_halvings_u - counts_before.step_halvings_u
                << " step halvings in this time step." << std::endl;
    if (m_n_damped_newton_steps_d > counts_before.damped_newton_steps_d)
      m_logfile << "  Line search (d): "
                << m_n_damped_newton_steps_d -
                     counts_before.damped_newton_steps_d
                << " damped Newton steps, "
                << m_n_step_halvings_d - counts_before.step_halvings_d
                << " step halvings in this time step." << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::accelerate_or_relax(
    StaggeredIterate  &iterate,
    const unsigned int iter_stagger,
    const unsigned int newton_itrs_u,
    const unsigned int newton_itrs_d)
  {
    // Combination Anderson acceleration and over-relaxation
    // The first iteration (iter_stagger = 1) should not
    // participate in either the relaxation or Anderson
    // acceleration, since this step contains the increment of the
    // Dirichlet BC. Because in the FIRST staggered iteration,
    // inhomogeneous boundary conditions are applied, we take the
    // full step (omega = 1.0) to properly enforce the increment
    // of the boundary conditions. In the subsequent steps, all
    // the increments at the Dirichlet BC are simply zero. Taking
    // a scaled increment will not have any impact. A sub-solve
    // that stops at its cap returns the cap (it cannot tell
    // convergence exactly at the cap apart; treated as capped).
    // The first iteration does not take part in the acceleration
    // anyway.
    const auto suspend_acceleration = [&](const std::string &reason) {
      iterate.acceleration_suspended = true;
      iterate.clear_history();
      log_message("Acceleration suspended for the rest of this time step (" +
                  reason + " in iteration " + std::to_string(iter_stagger) +
                  ").");
    };

    if (m_parameters.m_suspend_acceleration_on_capped_subsolve &&
        (newton_itrs_u >= m_parameters.m_max_iterations_u ||
         newton_itrs_d >= m_parameters.m_max_iterations_d))
      {
        suspend_acceleration(newton_itrs_u >= m_parameters.m_max_iterations_u ?
                               "u-Newton hit its cap" :
                               "d-Newton hit its cap");
        return;
      }

    TimerOutput::Scope timer_section(m_timer,
                                     "Staggered acceleration or relaxation");

    // Over-relaxation re-solves the d-subproblem. With the
    // safeguard, if that d-solve hits its cap, the relaxed state
    // is rejected (the state before the relaxation is restored)
    // and the acceleration is suspended as above.
    const auto relax = [&]() {
      if (!m_parameters.m_suspend_acceleration_on_capped_subsolve)
        {
          over_relaxation_step(iterate, iter_stagger);
          return;
        }

      const StaggeredBackup backup = save_iterate(iterate);

      const unsigned int newton_itrs_d_relaxation =
        over_relaxation_step(iterate, iter_stagger);

      if (newton_itrs_d_relaxation >= m_parameters.m_max_iterations_d)
        {
          restore_iterate(backup, iterate);
          suspend_acceleration("d-Newton in the over-relaxation hit its cap, "
                               "relaxed state rejected");
        }
    };

    const bool omega_active =
      std::fabs(m_parameters.m_over_relaxation_omega - 1.0) > 1.0e-6;

    if (!iterate.relaxation_flag)
      {
        if (iterate.total_residual_l2 <= iterate.total_residual_l2_previous)
          {
            // Anderson acceleration or do nothing
            if (m_parameters.m_anderson_depth > 0)
              {
                const StaggeredBackup backup = save_iterate(iterate);

                const bool anderson_accepted =
                  anderson_acceleration_step(iterate);

                // Anderson step rejected (residual increased
                // or step against the plain increment):
                // switch to relaxation in the following step
                // and recover the state before Anderson
                // acceleration
                if (!anderson_accepted)
                  {
                    iterate.relaxation_flag = true;
                    restore_iterate(backup, iterate);
                  }
              } // Anderson acceleration or do nothing
          }
        else
          {
            // Over-relaxation (if omega = 1.0, no relaxation,
            // do nothing) we apply relaxation and recalculate
            // solution increment and residual
            if (omega_active)
              {
                relax();
              }

            // reset relaxation_flag
            iterate.relaxation_flag = true;
          }
      } // !relaxation_flag
    else
      {
        if (iterate.consecutive_residual_reduction <
              m_parameters.m_omega_aa_switch ||
            iterate.total_residual_l2 > iterate.total_residual_l2_previous)
          {
            if (iterate.total_residual_l2 <= iterate.total_residual_l2_previous)
              ++iterate.consecutive_residual_reduction;
            else // consecutive reduction is interupted,
                 // recount
              iterate.consecutive_residual_reduction = 0;

            // Over-relaxation (if omega = 1.0, no relaxation,
            // do nothing) we apply relaxation and recalculate
            // solution increment and residual we only apply
            // over-relaxation if the residuals goes up,
            // otherwise do nothing (a regular iteration step
            // without relaxation or acceleration)
            if (omega_active &&
                iterate.total_residual_l2 > iterate.total_residual_l2_previous)
              {
                relax();
              }
          }
        else
          {
            // Switch back from over-relaxation to Anderson
            if (m_parameters.m_anderson_depth > 0)
              {
                // Restart Anderson: clear the history and
                // record the current iterate as its first
                // entry. With one entry, this call does not
                // accelerate (no change of the solution); the
                // Anderson step in the next staggered
                // iteration then has two entries and can
                // accelerate right away.
                iterate.clear_history();

                anderson_acceleration_step(iterate);
              } // Anderson acceleration or do nothing

            // reset relaxation_flag
            iterate.relaxation_flag = false;

            // reset consecutive residual reduction count
            iterate.consecutive_residual_reduction = 0;
          }
      } // relaxation_flag == true
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::finish_time_step(const RunStatistics &statistics)
  {
    update_history_field_step();

    // .vtu every 'VTU output interval' steps and always the last step
    const bool last_step =
      !(m_time.current() < m_time.end() - m_time.get_delta_t() * 1.0e-6);
    if (m_time.get_timestep() % m_parameters.m_vtu_output_interval == 0 ||
        last_step)
      output_results();

    // one evaluation on the converged state: strain energy, crack
    // energy dissipation, and their sum (the energy functional)
    const auto [strain_energy, crack_energy] =
      calculate_total_strain_energy_and_crack_energy_dissipation();
    const double energy_functional = strain_energy + crack_energy;

    m_logfile << "  Energy: total energy " << std::scientific
              << std::setprecision(6) << energy_functional << ", strain energy "
              << strain_energy << ", crack energy " << crack_energy
              << std::endl;

    std::pair<double, std::array<double, 3>> time_energy;
    time_energy.first     = m_time.current();
    time_energy.second[0] = strain_energy;
    time_energy.second[1] = crack_energy;
    time_energy.second[2] = energy_functional;
    m_history_energy.push_back(time_energy);

    int face_ID = m_parameters.m_reaction_force_face_id;
    if (face_ID >= 0)
      calculate_reaction_force(face_ID);

    // work of the dead loads on the full displacement, with the function the
    // u line search uses (checked against Clapeyron's theorem in the
    // regression case bar_surface_traction)
    const bool has_body_force = m_parameters.m_x_component != 0.0 ||
                                m_parameters.m_y_component != 0.0 ||
                                (dim == 3 && m_parameters.m_z_component != 0.0);
    if (surface_traction_active() || has_body_force)
      m_logfile << "  External work of the dead loads: " << std::scientific
                << std::setprecision(10)
                << calculate_external_work_u(m_solution_u) << std::endl;

    write_history_data();

    if (m_parameters.m_checkpoint_interval > 0 &&
        (m_time.get_timestep() % m_parameters.m_checkpoint_interval == 0 ||
         last_step))
      write_checkpoint(statistics);

    // legend of the row labels of the iteration table, if Anderson
    // acceleration (depth > 0) or over-relaxation (omega != 1, same test
    // as in the staggered loop) is on
    if (m_parameters.m_output_iteration_history &&
        (m_parameters.m_anderson_depth > 0 ||
         std::fabs(m_parameters.m_over_relaxation_omega - 1.0) > 1.0e-6))
      m_logfile << "  AA = Anderson acceleration, AA rej = Anderson "
                   "acceleration rejected (residual increased"
                << (m_parameters.m_reject_reversing_anderson_step ?
                      " or step against the plain increment" :
                      "")
                << "), OR = over-relaxation" << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::print_summary(const RunStatistics &statistics)
  {
    m_logfile << std::endl << "Summary" << std::endl;
    log_key_value("Time steps", m_time.get_timestep());
    log_key_value("Staggered iterations",
                  std::to_string(statistics.total_outer_loop_iters) + " (max " +
                    std::to_string(statistics.max_outer_loop_iters) +
                    " in time step " +
                    std::to_string(statistics.max_outer_loop_timestep) + ")");
    log_key_value("Linear solves", statistics.total_linear_solves);

    if (m_parameters.m_type_linear_solver == LinearSolverType::direct)
      for (const auto &[name, solver] :
           {std::pair<const char *,
                      const usr_direct_solver::SymmetricDirectSolver *>{
              "Direct solver u", &m_direct_solver_u},
            {"Direct solver d", &m_direct_solver_d}})
        log_key_value(name,
                      std::to_string(solver->n_cholesky_factorizations()) +
                        " Cholesky, " +
                        std::to_string(solver->n_lu_factorizations()) +
                        " LU (not positive definite)");

    if (m_parameters.m_phasefield_lower_bound != PhasefieldLowerBound::none ||
        has_phasefield_upper_bound())
      log_key_value("Hanging d DoFs out of bounds",
                    std::to_string(m_n_hanging_dofs_out_of_bounds_d) +
                      " (constraints re-imposed)");

    if (m_parameters.m_phasefield_lower_bound != PhasefieldLowerBound::none &&
        !has_phasefield_upper_bound())
      log_key_value("Accelerated d limited at 1",
                    std::to_string(m_n_upper_limited_dofs_d) + " DoF updates");

    if (m_parameters.m_anderson_depth > 0)
      log_key_value("Anderson steps rejected",
                    std::to_string(m_n_anderson_rejected_residual) +
                      " residual increased" +
                      (m_parameters.m_reject_reversing_anderson_step ?
                         ", " +
                           std::to_string(m_n_anderson_rejected_reversing) +
                           " against the plain increment" :
                         std::string()));

    if (m_parameters.m_line_search_u)
      log_key_value("Line search u",
                    std::to_string(m_n_damped_newton_steps_u) +
                      " damped Newton steps, " +
                      std::to_string(m_n_step_halvings_u) + " step halvings");

    if (m_parameters.m_line_search_d)
      log_key_value("Line search d",
                    std::to_string(m_n_damped_newton_steps_d) +
                      " damped Newton steps, " +
                      std::to_string(m_n_step_halvings_d) + " step halvings, " +
                      std::to_string(m_n_line_search_skipped_d) +
                      " skipped (no descent)");
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
