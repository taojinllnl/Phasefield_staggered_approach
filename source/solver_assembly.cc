/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */
// Solver: assembly of the u and d systems and residuals, reaction force,
// energies, crack driving force

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  struct PhaseFieldSplitSolve<dim>::ScratchData_U
  {
    FEValues<dim>     m_fe_values;
    FEFaceValues<dim> m_fe_face_values;

    std::vector<std::vector<Tensor<1, dim>>>
      m_Nx_disp; // shape function values for displacement
    std::vector<std::vector<Tensor<2, dim>>>
      m_grad_Nx_disp; // gradient of shape function values for displacement
    std::vector<std::vector<SymmetricTensor<2, dim>>>
      m_symm_grad_Nx_disp; // symmetric gradient of shape function values for
                           // displacement

    ScratchData_U(const FiniteElement<dim> &fe_cell,
                  const QGauss<dim>        &qf_cell,
                  const UpdateFlags         uf_cell,
                  const QGauss<dim - 1>    &qf_face,
                  const UpdateFlags         uf_face)
      : m_fe_values(fe_cell, qf_cell, uf_cell)
      , m_fe_face_values(fe_cell, qf_face, uf_face)
      , m_Nx_disp(qf_cell.size(),
                  std::vector<Tensor<1, dim>>(fe_cell.n_dofs_per_cell()))
      , m_grad_Nx_disp(qf_cell.size(),
                       std::vector<Tensor<2, dim>>(fe_cell.n_dofs_per_cell()))
      , m_symm_grad_Nx_disp(qf_cell.size(),
                            std::vector<SymmetricTensor<2, dim>>(
                              fe_cell.n_dofs_per_cell()))
    {}

    ScratchData_U(const ScratchData_U &rhs)
      : m_fe_values(rhs.m_fe_values.get_fe(),
                    rhs.m_fe_values.get_quadrature(),
                    rhs.m_fe_values.get_update_flags())
      , m_fe_face_values(rhs.m_fe_face_values.get_fe(),
                         rhs.m_fe_face_values.get_quadrature(),
                         rhs.m_fe_face_values.get_update_flags())
      , m_Nx_disp(rhs.m_Nx_disp)
      , m_grad_Nx_disp(rhs.m_grad_Nx_disp)
      , m_symm_grad_Nx_disp(rhs.m_symm_grad_Nx_disp)
    {}

    void
    reset()
    {
      const unsigned int n_q_points      = m_Nx_disp.size();
      const unsigned int n_dofs_per_cell = m_Nx_disp[0].size();
      for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          Assert(m_Nx_disp[q_point].size() == n_dofs_per_cell,
                 ExcInternalError());

          Assert(m_grad_Nx_disp[q_point].size() == n_dofs_per_cell,
                 ExcInternalError());

          Assert(m_symm_grad_Nx_disp[q_point].size() == n_dofs_per_cell,
                 ExcInternalError());

          for (unsigned int k = 0; k < n_dofs_per_cell; ++k)
            {
              m_Nx_disp[q_point][k]           = 0.0;
              m_grad_Nx_disp[q_point][k]      = 0.0;
              m_symm_grad_Nx_disp[q_point][k] = 0.0;
            }
        }
    }
  };

  template <int dim>
  struct PhaseFieldSplitSolve<dim>::ScratchData_D
  {
    FEValues<dim> m_fe_values;

    std::vector<std::vector<double>>
      m_Nx; // shape function values for phase-field
    std::vector<std::vector<Tensor<1, dim>>> m_grad_Nx;
    const Vector<double>                    &m_solution_previous_phasefield;
    std::vector<double>                      m_old_phasefield_cell;

    ScratchData_D(const FiniteElement<dim> &fe_cell,
                  const QGauss<dim>        &qf_cell,
                  const UpdateFlags         uf_cell,
                  const Vector<double>     &solution_old_phasefield)
      : m_fe_values(fe_cell, qf_cell, uf_cell)
      , m_Nx(qf_cell.size(), std::vector<double>(fe_cell.n_dofs_per_cell()))
      , m_grad_Nx(qf_cell.size(),
                  std::vector<Tensor<1, dim>>(fe_cell.n_dofs_per_cell()))
      , m_solution_previous_phasefield(solution_old_phasefield)
      , m_old_phasefield_cell(qf_cell.size())
    {}

    ScratchData_D(const ScratchData_D &rhs)
      : m_fe_values(rhs.m_fe_values.get_fe(),
                    rhs.m_fe_values.get_quadrature(),
                    rhs.m_fe_values.get_update_flags())
      , m_Nx(rhs.m_Nx)
      , m_grad_Nx(rhs.m_grad_Nx)
      , m_solution_previous_phasefield(rhs.m_solution_previous_phasefield)
      , m_old_phasefield_cell(rhs.m_old_phasefield_cell)
    {}

    void
    reset()
    {
      const unsigned int n_q_points      = m_Nx.size();
      const unsigned int n_dofs_per_cell = m_Nx[0].size();
      for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          Assert(m_Nx[q_point].size() == n_dofs_per_cell, ExcInternalError());

          Assert(m_grad_Nx[q_point].size() == n_dofs_per_cell,
                 ExcInternalError());

          m_old_phasefield_cell[q_point] = 0.0;
          for (unsigned int k = 0; k < n_dofs_per_cell; ++k)
            {
              m_Nx[q_point][k]      = 0.0;
              m_grad_Nx[q_point][k] = 0.0;
            }
        }
    }
  };

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::assemble_system_d()
  {
    TimerOutput::Scope timer_section(m_timer, "Subproblem d: assemble system");

    m_tangent_matrix_d = 0.0;
    m_system_rhs_d     = 0.0;

    const UpdateFlags uf_cell(update_values | update_gradients |
                              update_JxW_values);

    PerTaskData_Assembly<true> per_task_data(m_fe_d.n_dofs_per_cell());
    ScratchData_D              scratch_data(m_fe_d,
                               m_qf_cell,
                               uf_cell,
                               m_solution_previous_d);

    auto worker =
      [this](const typename DoFHandler<dim>::active_cell_iterator &cell,
             ScratchData_D                                        &scratch,
             PerTaskData_Assembly<true>                           &data) {
        this->template assemble_one_cell_d<true>(cell, scratch, data);
      };

    auto copier = [this](const PerTaskData_Assembly<true> &data) {
      this->m_constraints_d.distribute_local_to_global(data.m_cell_matrix,
                                                       data.m_cell_rhs,
                                                       data.m_local_dof_indices,
                                                       m_tangent_matrix_d,
                                                       m_system_rhs_d);
    };

    WorkStream::run(m_dof_handler_d.active_cell_iterators(),
                    worker,
                    copier,
                    scratch_data,
                    per_task_data);
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::assemble_system_u()
  {
    TimerOutput::Scope timer_section(m_timer, "Subproblem u: assemble system");

    m_tangent_matrix_u = 0.0;
    m_system_rhs_u     = 0.0;

    const UpdateFlags uf_cell(update_values | update_gradients |
                              update_quadrature_points | update_JxW_values);
    const UpdateFlags uf_face(update_values | update_normal_vectors |
                              update_JxW_values);

    PerTaskData_Assembly<true> per_task_data(m_fe_u.n_dofs_per_cell());
    ScratchData_U scratch_data(m_fe_u, m_qf_cell, uf_cell, m_qf_face, uf_face);

    auto worker =
      [this](const typename DoFHandler<dim>::active_cell_iterator &cell,
             ScratchData_U                                        &scratch,
             PerTaskData_Assembly<true>                           &data) {
        this->template assemble_one_cell_u<true>(cell, scratch, data);
      };

    auto copier = [this](const PerTaskData_Assembly<true> &data) {
      this->m_constraints_u.distribute_local_to_global(data.m_cell_matrix,
                                                       data.m_cell_rhs,
                                                       data.m_local_dof_indices,
                                                       m_tangent_matrix_u,
                                                       m_system_rhs_u);
    };

    WorkStream::run(m_dof_handler_u.active_cell_iterators(),
                    worker,
                    copier,
                    scratch_data,
                    per_task_data);
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::assemble_rhs_u()
  {
    TimerOutput::Scope timer_section(m_timer, "Subproblem u: assemble RHS");

    m_system_rhs_u = 0.0;

    const UpdateFlags uf_cell(update_values | update_gradients |
                              update_quadrature_points | update_JxW_values);
    const UpdateFlags uf_face(update_values | update_normal_vectors |
                              update_JxW_values);

    PerTaskData_Assembly<false> per_task_data(m_fe_u.n_dofs_per_cell());
    ScratchData_U scratch_data(m_fe_u, m_qf_cell, uf_cell, m_qf_face, uf_face);

    auto worker =
      [this](const typename DoFHandler<dim>::active_cell_iterator &cell,
             ScratchData_U                                        &scratch,
             PerTaskData_Assembly<false>                          &data) {
        this->template assemble_one_cell_u<false>(cell, scratch, data);
      };

    auto copier = [this](const PerTaskData_Assembly<false> &data) {
      this->m_constraints_u.distribute_local_to_global(data.m_cell_rhs,
                                                       data.m_local_dof_indices,
                                                       m_system_rhs_u);
    };

    WorkStream::run(m_dof_handler_u.active_cell_iterators(),
                    worker,
                    copier,
                    scratch_data,
                    per_task_data);
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::assemble_rhs_d()
  {
    TimerOutput::Scope timer_section(m_timer, "Subproblem d: assemble RHS");

    m_system_rhs_d = 0.0;

    const UpdateFlags uf_cell(update_values | update_gradients |
                              update_JxW_values);

    PerTaskData_Assembly<false> per_task_data(m_fe_d.n_dofs_per_cell());
    ScratchData_D               scratch_data(m_fe_d,
                               m_qf_cell,
                               uf_cell,
                               m_solution_previous_d);

    auto worker =
      [this](const typename DoFHandler<dim>::active_cell_iterator &cell,
             ScratchData_D                                        &scratch,
             PerTaskData_Assembly<false>                          &data) {
        this->template assemble_one_cell_d<false>(cell, scratch, data);
      };

    auto copier = [this](const PerTaskData_Assembly<false> &data) {
      this->m_constraints_d.distribute_local_to_global(data.m_cell_rhs,
                                                       data.m_local_dof_indices,
                                                       m_system_rhs_d);
    };

    WorkStream::run(m_dof_handler_d.active_cell_iterators(),
                    worker,
                    copier,
                    scratch_data,
                    per_task_data);
  }

  // -R of the u-subproblem on one cell (stress, body force, surface
  // traction) and, with with_matrix, the tangent; shared by assemble_system_u,
  // assemble_rhs_u and calculate_reaction_force
  template <int dim>
  template <bool with_matrix>
  void
  PhaseFieldSplitSolve<dim>::assemble_one_cell_u(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    ScratchData_U                                        &scratch,
    PerTaskData_Assembly<with_matrix>                    &data) const
  {
    data.reset();
    scratch.reset();
    scratch.m_fe_values.reinit(cell);
    cell->get_dof_indices(data.m_local_dof_indices);

    const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
      m_quadrature_point_history.get_data(cell);
    Assert(lqph.size() == m_n_q_points, ExcInternalError());

    const FEValuesExtractors::Vector displacements(0);

    std::vector<Tensor<1, dim>> rhs_values(m_n_q_points);

    right_hand_side(scratch.m_fe_values.get_quadrature_points(),
                    rhs_values,
                    m_parameters.m_x_component * 1.0,
                    m_parameters.m_y_component * 1.0,
                    m_parameters.m_z_component * 1.0);

    for (const unsigned int q_point :
         scratch.m_fe_values.quadrature_point_indices())
      {
        for (const unsigned int k : scratch.m_fe_values.dof_indices())
          {
            scratch.m_Nx_disp[q_point][k] =
              scratch.m_fe_values[displacements].value(k, q_point);
            scratch.m_grad_Nx_disp[q_point][k] =
              scratch.m_fe_values[displacements].gradient(k, q_point);
            scratch.m_symm_grad_Nx_disp[q_point][k] =
              symmetrize(scratch.m_grad_Nx_disp[q_point][k]);
          }
      }

    for (const unsigned int q_point :
         scratch.m_fe_values.quadrature_point_indices())
      {
        const SymmetricTensor<2, dim> &cauchy_stress =
          lqph[q_point]->get_cauchy_stress();

        const SymmetricTensor<4, dim> &mechanical_C =
          lqph[q_point]->get_mechanical_C();

        const std::vector<Tensor<1, dim>> &N_disp = scratch.m_Nx_disp[q_point];
        const std::vector<SymmetricTensor<2, dim>> &symm_grad_N_disp =
          scratch.m_symm_grad_Nx_disp[q_point];
        const double JxW = scratch.m_fe_values.JxW(q_point);

        SymmetricTensor<2, dim> symm_grad_Nx_i_x_C;

        for (const unsigned int i : scratch.m_fe_values.dof_indices())
          {
            // Notice that in the Newton-Raphson iteration, we are solving
            // Ax = -r. Therefore, the right-hand side term should be the
            // negative of the residual
            data.m_cell_rhs(i) -= symm_grad_N_disp[i] * cauchy_stress * JxW;

            // contributions from the body force to right-hand side
            data.m_cell_rhs(i) += N_disp[i] * rhs_values[q_point] * JxW;

            if constexpr (with_matrix)
              {
                symm_grad_Nx_i_x_C = symm_grad_N_disp[i] * mechanical_C;

                for (const unsigned int j :
                     scratch.m_fe_values.dof_indices_ending_at(i))
                  data.m_cell_matrix(i, j) +=
                    symm_grad_Nx_i_x_C * symm_grad_N_disp[j] * JxW;
              }
          } // i
      } // q_point

    // surface normal traction t = value * n, dead load on the reference
    // configuration (no tangent contribution); must match
    // calculate_external_work_u
    if (surface_traction_active())
      {
        const double traction_value = current_surface_normal_traction();
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() &&
              face->boundary_id() == static_cast<types::boundary_id>(
                                       m_parameters.m_surface_traction_id))
            {
              scratch.m_fe_face_values.reinit(cell, face);

              for (const unsigned int f_q_point :
                   scratch.m_fe_face_values.quadrature_point_indices())
                {
                  const Tensor<1, dim> &N =
                    scratch.m_fe_face_values.normal_vector(f_q_point);

                  const Tensor<1, dim> traction = traction_value * N;

                  for (const unsigned int i : scratch.m_fe_values.dof_indices())
                    {
                      const Tensor<1, dim> Nx =
                        scratch.m_fe_face_values[displacements].value(
                          i, f_q_point);
                      const double JxW =
                        scratch.m_fe_face_values.JxW(f_q_point);
                      data.m_cell_rhs(i) += Nx * traction * JxW;
                    }
                }
            }
      }

    if constexpr (with_matrix)
      for (const unsigned int i : scratch.m_fe_values.dof_indices())
        for (const unsigned int j :
             scratch.m_fe_values.dof_indices_starting_at(i + 1))
          data.m_cell_matrix(i, j) = data.m_cell_matrix(j, i);
  }

  // -R of the phase-field subproblem on one cell and, with with_matrix, the
  // tangent; shared by assemble_system_d and assemble_rhs_d
  template <int dim>
  template <bool with_matrix>
  void
  PhaseFieldSplitSolve<dim>::assemble_one_cell_d(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    ScratchData_D                                        &scratch,
    PerTaskData_Assembly<with_matrix>                    &data) const
  {
    data.reset();
    scratch.reset();
    scratch.m_fe_values.reinit(cell);
    cell->get_dof_indices(data.m_local_dof_indices);

    scratch.m_fe_values.get_function_values(
      scratch.m_solution_previous_phasefield, scratch.m_old_phasefield_cell);

    const bool current_crack_driving_force = use_current_crack_driving_force();

    const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
      m_quadrature_point_history.get_data(cell);
    Assert(lqph.size() == m_n_q_points, ExcInternalError());

    const double delta_time = m_time.get_delta_t();

    for (const unsigned int q_point :
         scratch.m_fe_values.quadrature_point_indices())
      {
        for (const unsigned int k : scratch.m_fe_values.dof_indices())
          {
            scratch.m_Nx[q_point][k] =
              scratch.m_fe_values.shape_value(k, q_point);
            scratch.m_grad_Nx[q_point][k] =
              scratch.m_fe_values.shape_grad(k, q_point);
          }
      }

    for (unsigned int q_point : scratch.m_fe_values.quadrature_point_indices())
      {
        const double length_scale = lqph[q_point]->get_length_scale();
        const double gc  = lqph[q_point]->get_critical_energy_release_rate();
        const double eta = lqph[q_point]->get_viscosity();

        const double p  = lqph[q_point]->get_p();
        const double a1 = lqph[q_point]->get_a1();
        const double a2 = lqph[q_point]->get_a2();
        const double a3 = lqph[q_point]->get_a3();

        const double history_value =
          crack_driving_force(*lqph[q_point], current_crack_driving_force);

        const double phasefield_value = lqph[q_point]->get_phase_field_value();
        const Tensor<1, dim> phasefield_grad =
          lqph[q_point]->get_phase_field_gradient();

        const std::vector<double>         &N      = scratch.m_Nx[q_point];
        const std::vector<Tensor<1, dim>> &grad_N = scratch.m_grad_Nx[q_point];
        const double old_phasefield = scratch.m_old_phasefield_cell[q_point];
        const double JxW            = scratch.m_fe_values.JxW(q_point);

        const double phasefield_coeff_const =
          phasefield_coefficient_constant(m_parameters.m_phasefield_model);

        const double phasefield_geo_derivative =
          phasefield_geometry_function_derivative(
            phasefield_value, m_parameters.m_phasefield_model);

        // g'(d) at this quadrature point, and alpha''(d), g''(d) for the
        // tangent
        const double degradation_derivative = degradation_function_derivative(
          phasefield_value, p, a1, a2, a3, m_parameters.m_phasefield_model);
        double phasefield_geo_2nd_order_derivative = 0.0;
        double degradation_2nd_derivative          = 0.0;
        if constexpr (with_matrix)
          {
            phasefield_geo_2nd_order_derivative =
              phasefield_geometry_function_2nd_order_derivative(
                phasefield_value, m_parameters.m_phasefield_model);
            degradation_2nd_derivative =
              degradation_function_2nd_order_derivative(
                phasefield_value,
                p,
                a1,
                a2,
                a3,
                m_parameters.m_phasefield_model);
          }

        // coefficient of N_i N_j in the tangent (local Hessian); the
        // convexified tangent clamps it at 0 (modified Newton, SPD)
        double local_hessian = 0.0;
        if constexpr (with_matrix)
          {
            local_hessian = gc / length_scale / phasefield_coeff_const *
                              phasefield_geo_2nd_order_derivative +
                            eta / delta_time +
                            degradation_2nd_derivative * history_value;
            if (m_parameters.m_phasefield_tangent ==
                PhasefieldTangent::convexified)
              local_hessian = std::max(local_hessian, 0.0);
          }

        for (unsigned int i : scratch.m_fe_values.dof_indices())
          {
            if constexpr (with_matrix)
              for (unsigned int j :
                   scratch.m_fe_values.dof_indices_ending_at(i))
                {
                  data.m_cell_matrix(i, j) +=
                    (local_hessian * N[i] * N[j] +
                     2.0 / phasefield_coeff_const * gc * length_scale *
                       grad_N[i] * grad_N[j]) *
                    JxW;
                } // j
            // the negative residual -dE/dd (the phase-field subproblem is
            // nonlinear for the cohesive models)
            data.m_cell_rhs(i) -=
              (2.0 / phasefield_coeff_const * gc * length_scale * grad_N[i] *
                 phasefield_grad +
               (gc / length_scale / phasefield_coeff_const *
                  phasefield_geo_derivative +
                eta / delta_time * (phasefield_value - old_phasefield) +
                degradation_derivative * history_value) *
                 N[i]) *
              JxW;
          } // i
      } // q_point

    if constexpr (with_matrix)
      for (const unsigned int i : scratch.m_fe_values.dof_indices())
        for (const unsigned int j :
             scratch.m_fe_values.dof_indices_starting_at(i + 1))
          data.m_cell_matrix(i, j) = data.m_cell_matrix(j, i);
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::crack_driving_force(
    const PointHistory<dim> &qph,
    const bool               current_driving_force) const
  {
    // H in the phase-field energy g(d) H (fixed during the d-solve), already
    // scaled by (1 - k) of the mechanical residual stiffness
    double history_value;
    if (current_driving_force)
      {
        // bound "previous step": d >= d_n enforces irreversibility, and
        // the elastic threshold follows from the bound at d = 0
        history_value = qph.get_current_positive_strain_energy();
      }
    else
      {
        // history maximum, with the threshold floor for non-AT2 models
        history_value = std::max({qph.get_history_max_positive_strain_energy(),
                                  qph.get_current_positive_strain_energy(),
                                  qph.get_history_energy_threshold()});
      }
    // residual stiffness: g_k(d) = (1 - k) g(d) + k, so g_k' = (1 - k) g'
    history_value *= 1.0 - qph.get_residual_k();
    return history_value;
  }

  template <int dim>
  std::vector<double>
  PhaseFieldSplitSolve<dim>::crack_driving_force_at_qps() const
  {
    // H at every QP (cells of m_dof_handler_d in order), from the QP data
    const bool current_driving_force = use_current_crack_driving_force();
    std::vector<double> driving_force;
    driving_force.reserve(m_triangulation.n_active_cells() * m_n_q_points);
    for (const auto &cell : m_dof_handler_d.active_cell_iterators())
      {
        const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell);
        for (unsigned int q = 0; q < m_n_q_points; ++q)
          driving_force.push_back(
            crack_driving_force(*lqph[q], current_driving_force));
      }
    return driving_force;
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::calculate_energy_d(
    const std::vector<double> &driving_force) const
  {
    // Energy of the phase-field subproblem for a given crack driving force H
    // per QP (crack_driving_force_at_qps), evaluated at the d in the QP data:
    //   E_d = sum [g(d) H + gc/c_alpha (alpha(d)/l + l |grad d|^2)
    //              + eta/(2 dt) (d - d_n)^2] JxW.
    // Merit function of line_search_newton_d, which passes H of the state
    // at the start of the line search: H is not constant in d in general
    // (3D plane-stress split: eps_zz and hence psi+ depend on g(d)), but the
    // residual contains g'(d) H only, so E_d with H frozen has exactly the
    // derivative R at the start of the line search.
    const double phasefield_coeff_const =
      phasefield_coefficient_constant(m_parameters.m_phasefield_model);
    const double delta_time = m_time.get_delta_t();

    FEValues<dim>       fe_values(m_fe_d,
                            m_qf_cell,
                            update_values | update_JxW_values);
    std::vector<double> old_phasefield(m_n_q_points);

    double       energy = 0.0;
    unsigned int index  = 0;
    for (const auto &cell : m_dof_handler_d.active_cell_iterators())
      {
        fe_values.reinit(cell);
        fe_values.get_function_values(m_solution_previous_d, old_phasefield);
        const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell);

        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            const PointHistory<dim> &qph = *lqph[q];
            const double             d   = qph.get_phase_field_value();
            const double             l   = qph.get_length_scale();
            const double gc  = qph.get_critical_energy_release_rate();
            const double eta = qph.get_viscosity();
            const double g =
              degradation_function(d,
                                   qph.get_p(),
                                   qph.get_a1(),
                                   qph.get_a2(),
                                   qph.get_a3(),
                                   m_parameters.m_phasefield_model);
            const double alpha =
              phasefield_geometry_function(d, m_parameters.m_phasefield_model);
            const Tensor<1, dim> grad_d = qph.get_phase_field_gradient();

            energy +=
              (g * driving_force[index++] +
               gc / phasefield_coeff_const * (alpha / l + l * grad_d * grad_d) +
               0.5 * eta / delta_time * (d - old_phasefield[q]) *
                 (d - old_phasefield[q])) *
              fe_values.JxW(q);
          }
      }
    return energy;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::calculate_reaction_force(unsigned int face_ID)
  {
    TimerOutput::Scope timer_section(m_timer, "Reaction force");

    // -R of the u-subproblem with the same cell worker as assemble_rhs_u
    // (stress, body force, surface traction), but copied into the global
    // vector without the constraints: distribute_local_to_global would drop
    // the Dirichlet DoFs, whose entries are the reaction forces.
    Vector<double> system_rhs(m_dof_handler_u.n_dofs());

    const UpdateFlags uf_cell(update_values | update_gradients |
                              update_quadrature_points | update_JxW_values);
    const UpdateFlags uf_face(update_values | update_normal_vectors |
                              update_JxW_values);

    PerTaskData_Assembly<false> per_task_data(m_fe_u.n_dofs_per_cell());
    ScratchData_U scratch_data(m_fe_u, m_qf_cell, uf_cell, m_qf_face, uf_face);

    auto worker =
      [this](const typename DoFHandler<dim>::active_cell_iterator &cell,
             ScratchData_U                                        &scratch,
             PerTaskData_Assembly<false>                          &data) {
        this->template assemble_one_cell_u<false>(cell, scratch, data);
      };

    auto copier = [&system_rhs](const PerTaskData_Assembly<false> &data) {
      for (unsigned int i = 0; i < data.m_local_dof_indices.size(); ++i)
        system_rhs(data.m_local_dof_indices[i]) += data.m_cell_rhs(i);
    };

    WorkStream::run(m_dof_handler_u.active_cell_iterators(),
                    worker,
                    copier,
                    scratch_data,
                    per_task_data);

    // Sum the DoFs on the boundary per vector component. The component of a
    // DoF is taken from the finite element, not from its global index: the
    // pattern "index % dim" holds only for Q1/Q2 without DoF renumbering
    // (FESystem numbers the DoFs on a line component by component, so for
    // Q3 and higher the x and y DoFs of an edge are not interleaved).
    std::vector<double> reaction_force(dim, 0.0);

    for (unsigned int c = 0; c < dim; ++c)
      {
        const IndexSet boundary_dofs_c = DoFTools::extract_boundary_dofs(
          m_dof_handler_u,
          m_fe_u.component_mask(FEValuesExtractors::Scalar(c)),
          {static_cast<types::boundary_id>(face_ID)});

        for (const types::global_dof_index i : boundary_dofs_c)
          reaction_force[c] += system_rhs(i);
      }

    m_logfile << "  Reaction force on boundary " << face_ID << ": ("
              << std::scientific << std::setprecision(4);
    for (unsigned int i = 0; i < dim; ++i)
      m_logfile << (i > 0 ? ", " : "") << reaction_force[i];
    m_logfile << ')' << std::endl;

    std::pair<double, std::vector<double>> time_force;
    time_force.first  = m_time.current();
    time_force.second = reaction_force;
    m_history_reaction_force.push_back(time_force);
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::calculate_energy_functional() const
  {
    // energy functional = total strain energy + crack energy dissipation
    const auto [strain_energy, crack_energy] =
      calculate_total_strain_energy_and_crack_energy_dissipation();
    return strain_energy + crack_energy;
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::surface_traction_active() const
  {
    return m_parameters.m_surface_traction_id >= 0 &&
           m_parameters.m_surface_normal_traction != 0.0;
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::current_surface_normal_traction() const
  {
    // magnitude of t = value * n at the current time
    switch (m_parameters.m_surface_traction_ramp)
      {
        case LoadRamp::linear:
          return m_parameters.m_surface_normal_traction *
                 (m_time.current() / m_time.end());
        case LoadRamp::constant:
          return m_parameters.m_surface_normal_traction;
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  template <int dim>
  double
  PhaseFieldSplitSolve<dim>::calculate_external_work_u(
    const Vector<double> &displacement) const
  {
    // Work of the dead loads of the u-subproblem on the given displacement:
    // body force and surface normal traction. Must match the load terms in
    // assemble_one_cell_u (used for the system, the residual and the
    // reaction force).
    const bool has_traction = surface_traction_active();

    const bool has_body_force = m_parameters.m_x_component != 0.0 ||
                                m_parameters.m_y_component != 0.0 ||
                                (dim == 3 && m_parameters.m_z_component != 0.0);
    if (!has_body_force && !has_traction)
      return 0.0;

    const double traction_value =
      has_traction ? current_surface_normal_traction() : 0.0;

    FEValues<dim>                    fe_values(m_fe_u,
                            m_qf_cell,
                            update_values | update_quadrature_points |
                              update_JxW_values);
    FEFaceValues<dim>                fe_face_values(m_fe_u,
                                     m_qf_face,
                                     update_values | update_normal_vectors |
                                       update_JxW_values);
    const FEValuesExtractors::Vector displacements(0);

    std::vector<Tensor<1, dim>> u_values(m_n_q_points);
    std::vector<Tensor<1, dim>> body_force(m_n_q_points);
    std::vector<Tensor<1, dim>> u_face_values(m_qf_face.size());

    double work = 0.0;
    for (const auto &cell : m_dof_handler_u.active_cell_iterators())
      {
        fe_values.reinit(cell);
        if (has_body_force)
          {
            fe_values[displacements].get_function_values(displacement,
                                                         u_values);
            right_hand_side(fe_values.get_quadrature_points(),
                            body_force,
                            m_parameters.m_x_component * 1.0,
                            m_parameters.m_y_component * 1.0,
                            m_parameters.m_z_component * 1.0);
            for (const unsigned int q : fe_values.quadrature_point_indices())
              work += body_force[q] * u_values[q] * fe_values.JxW(q);
          }

        if (has_traction)
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary() &&
                face->boundary_id() == static_cast<types::boundary_id>(
                                         m_parameters.m_surface_traction_id))
              {
                fe_face_values.reinit(cell, face);
                fe_face_values[displacements].get_function_values(
                  displacement, u_face_values);
                for (const unsigned int q :
                     fe_face_values.quadrature_point_indices())
                  {
                    const Tensor<1, dim> traction =
                      traction_value * fe_face_values.normal_vector(q);
                    work += traction * u_face_values[q] * fe_face_values.JxW(q);
                  }
              }
      }
    return work;
  }

  template <int dim>
  std::pair<double, double>
  PhaseFieldSplitSolve<
    dim>::calculate_total_strain_energy_and_crack_energy_dissipation() const
  {
    double total_strain_energy      = 0.0;
    double crack_energy_dissipation = 0.0;

    FEValues<dim> fe_values(m_fe_u, m_qf_cell, update_JxW_values);

    for (const auto &cell : m_dof_handler_u.active_cell_iterators())
      {
        fe_values.reinit(cell);

        const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell);
        Assert(lqph.size() == m_n_q_points, ExcInternalError());

        for (unsigned int q_point = 0; q_point < m_n_q_points; ++q_point)
          {
            const double JxW = fe_values.JxW(q_point);
            total_strain_energy +=
              lqph[q_point]->get_total_strain_energy() * JxW;
            crack_energy_dissipation +=
              lqph[q_point]->get_crack_energy_dissipation() * JxW;
          }
      }

    return std::make_pair(total_strain_energy, crack_energy_dissipation);
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
