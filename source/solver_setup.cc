/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver: constructor, material data checks, grids, DoF setup and
// constraints, quadrature point data setup and update, mesh refinement

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  const MaterialParameters &
  PhaseFieldSplitSolve<dim>::material_parameters(
    const unsigned int material_id) const
  {
    const auto it = m_parameters.m_material_parameters.find(material_id);
    AssertThrow(it != m_parameters.m_material_parameters.end(),
                ExcMessage("The mesh has material id " +
                           std::to_string(material_id) +
                           ", but the parameter file has no subsection "
                           "\"Material region " +
                           std::to_string(material_id) +
                           "\" (or the id is missing in \"Material region "
                           "ids\")."));
    return it->second;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::check_material_data()
  {
    for (const auto &[material_region, mp] : m_parameters.m_material_parameters)
      {
        const double lame_lambda      = mp.lame_lambda;
        const double lame_mu          = mp.lame_mu;
        const double length_scale     = mp.length_scale;
        const double gc               = mp.gc;
        const double tensile_strength = mp.tensile_strength;
        const double p                = mp.p;
        const double a2               = mp.a2;
        const double a3               = mp.a3;

        const double poisson_ratio =
          lame_lambda / (2 * (lame_lambda + lame_mu));
        AssertThrow((poisson_ratio <= 0.5) && (poisson_ratio >= -1.0),
                    ExcMessage("Poisson ratio of material region " +
                               std::to_string(material_region) +
                               " is outside [-1, 0.5]."));

        const double c_alpha =
          phasefield_coefficient_constant(m_parameters.m_phasefield_model);
        const double E0 = mp.youngs_modulus_3d();

        m_logfile << "  Material region " << material_region << std::endl;
        log_key_value("Young's modulus E0", E0);
        log_key_value("Poisson ratio", poisson_ratio);

        if (m_parameters.m_phasefield_model == PhasefieldModel::AT2)
          {
            // ft, p, a2 and a3 are not used by AT2
          }
        else if (m_parameters.m_phasefield_model == PhasefieldModel::AT1)
          {
            const double proper_l =
              gc * E0 / (c_alpha * tensile_strength * tensile_strength);
            const double proper_ft =
              std::sqrt(gc * E0 / (c_alpha * length_scale));
            // ft = sqrt(gc E0 / (c_alpha l)); p, a2, a3 are not used
            log_key_value("ft from gc, E0, l", proper_ft);
            log_key_value("l from gc, E0, ft", proper_l);
          }
        else if (m_parameters.m_phasefield_model ==
                 PhasefieldModel::AT1_cohesive)
          {
            if (std::fabs(p - 1) < 1.0e-9)
              {
                log_key_value("Degradation", "quasi-linear");
                AssertThrow((a2 == 0) && (a3 == 0),
                            ExcMessage("For AT-1 quasi-linear cohesive model, "
                                       "a2 = a3 = 0"));
                double upper_l =
                  3.0 * gc * E0 / (4.0 * tensile_strength * tensile_strength);
                log_key_value("Upper limit of l",
                              number_text(upper_l) +
                                " (l = " + number_text(length_scale) + ")");
                AssertThrow(length_scale < upper_l,
                            ExcMessage("The provided length-scale is over the "
                                       "upper limit!"));
              }
            else if (std::fabs(p - 2) < 1.0e-9)
              {
                log_key_value("Degradation", "quasi-quadratic");
                AssertThrow((a2 >= 1) && (a3 == 0),
                            ExcMessage(
                              "For AT-1 quasi-quadratic cohesive model, "
                              "a2 >=1 and a3 = 0"));
                double upper_l =
                  3.0 * gc * E0 /
                  (4.0 * (a2 + 2) * tensile_strength * tensile_strength);
                log_key_value("Upper limit of l",
                              number_text(upper_l) +
                                " (l = " + number_text(length_scale) + ")");
                AssertThrow(length_scale < upper_l,
                            ExcMessage("The provided length-scale is over the "
                                       "upper limit!"));
              }
            else
              AssertThrow(false,
                          ExcMessage(
                            "For AT-1 cohesive model, "
                            "p = 1 (quasi-linear) or 2 (quasi-quadratic)"));
          }
        else if (m_parameters.m_phasefield_model == PhasefieldModel::PFCZM)
          {
            // g''(d) contains |1 - d|^(p - 2): infinite at d = 1 for p < 2,
            // except for p = 1, where that term vanishes
            AssertThrow(p == 1.0 || p >= 2.0,
                        ExcMessage("PFCZM needs Degradation exponent p = 1 or "
                                   "p >= 2 (material region " +
                                   std::to_string(material_region) +
                                   "): for other p, g''(d) is infinite at "
                                   "d = 1 (fully broken material)."));

            double lch     = gc * E0 / (tensile_strength * tensile_strength);
            double coeff   = 4.0 / (c_alpha * (a2 + p + 0.5));
            double upper_l = lch * coeff;

            log_key_value("Characteristic length lch", lch);
            // if the first step has negative total energy, l has to be
            // reduced further
            log_key_value("Upper limit of l",
                          number_text(upper_l) +
                            " (l = " + number_text(length_scale) + ")");

            AssertThrow(length_scale < upper_l,
                        ExcMessage("The provided length-scale is over the "
                                   "upper limit!"));
          }
        else
          {
            AssertThrow(
              false, ExcMessage("Chosen phase-field model not implemented!"));
          }
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::setup_qph()
  {
    log_key_value("Quadrature points per cell", m_n_q_points);

    m_quadrature_point_history.clear();
    for (const auto &cell : m_triangulation.active_cell_iterators())
      {
        m_quadrature_point_history.initialize(cell, m_n_q_points);
      }

    // model choices of the prm file, the same for all regions
    m_material_model_settings.phasefield_model =
      m_parameters.m_phasefield_model;
    m_material_model_settings.plane_stress = m_parameters.m_plane_stress;
    m_material_model_settings.plane_stress_split =
      m_parameters.m_plane_stress_split;

    // one shared set of constants per material region
    m_region_material_parameters.clear();
    for (const auto &[material_region, data] :
         m_parameters.m_material_parameters)
      {
        // the 3D plane-stress split needs sigma_zz monotonic in eps_zz
        AssertThrow(!(dim == 2 && m_material_model_settings.plane_stress &&
                      m_material_model_settings.plane_stress_split ==
                        PlaneStressSplit::three_d) ||
                      data.lame_lambda >= 0.0,
                    ExcMessage("Plane stress split = 3D needs Lame lambda "
                               ">= 0 (material region " +
                               std::to_string(material_region) + ")"));
        auto mp = std::make_shared<const MaterialParameters>(data);
        m_region_material_parameters[material_region] = std::move(mp);
      }

    for (const auto &cell : m_triangulation.active_cell_iterators())
      {
        const auto material_id = cell->material_id();
        // throws with a message naming the id if the parameter file has no
        // data for it
        material_parameters(material_id);
        const auto it = m_region_material_parameters.find(material_id);

        const std::vector<std::shared_ptr<PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell);
        Assert(lqph.size() == m_n_q_points, ExcInternalError());

        for (unsigned int q_point = 0; q_point < m_n_q_points; ++q_point)
          lqph[q_point]->setup_lqp(it->second, m_material_model_settings);
      }
  }

  template <int dim>
  Vector<double>
  PhaseFieldSplitSolve<dim>::get_total_solution_u(
    const Vector<double> &solution_delta_u) const
  {
    Vector<double> solution_total_u(m_solution_u);
    solution_total_u += solution_delta_u;
    return solution_total_u;
  }

  template <int dim>
  Vector<double>
  PhaseFieldSplitSolve<dim>::get_total_solution_d(
    const Vector<double> &solution_delta_d) const
  {
    Vector<double> solution_total_d(m_solution_d);
    solution_total_d += solution_delta_d;
    return solution_total_d;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::update_qph_incremental(
    const Vector<double> &solution_delta_u,
    const Vector<double> &solution_delta_d)
  {
    TimerOutput::Scope timer_section(m_timer, "Quadrature point update");

    const Vector<double> solution_total_u(
      get_total_solution_u(solution_delta_u));
    const Vector<double> solution_total_d(
      get_total_solution_d(solution_delta_d));

    const UpdateFlags uf_UQPH(update_values | update_gradients);
    PerTaskData_UQPH  per_task_data_UQPH;
    ScratchData_UQPH  scratch_data_UQPH(m_fe_u,
                                       m_fe_d,
                                       m_qf_cell,
                                       uf_UQPH,
                                       solution_total_u,
                                       solution_total_d,
                                       m_solution_previous_d,
                                       m_time.get_delta_t());

    auto worker = [this](const IteratorPair &synchronous_iterators,
                         ScratchData_UQPH   &scratch,
                         PerTaskData_UQPH   &data) {
      this->update_qph_incremental_one_cell(synchronous_iterators,
                                            scratch,
                                            data);
    };

    auto copier = [this](const PerTaskData_UQPH &data) {
      this->copy_local_to_global_UQPH(data);
    };

    WorkStream::run(IteratorPair(IteratorTuple(m_dof_handler_u.begin_active(),
                                               m_dof_handler_d.begin_active())),
                    IteratorPair(IteratorTuple(m_dof_handler_u.end(),
                                               m_dof_handler_d.end())),
                    worker,
                    copier,
                    scratch_data_UQPH,
                    per_task_data_UQPH);
  }

  template <int dim>
  struct PhaseFieldSplitSolve<dim>::PerTaskData_UQPH
  {
    void
    reset()
    {}
  };

  template <int dim>
  struct PhaseFieldSplitSolve<dim>::ScratchData_UQPH
  {
    const Vector<double> &m_solution_u_UQPH;
    const Vector<double> &m_solution_d_UQPH;
    const Vector<double> &m_solution_previous_d_UQPH;

    std::vector<SymmetricTensor<2, dim>> m_solution_symm_grads_u_cell;

    std::vector<double>         m_solution_values_phasefield_cell;
    std::vector<Tensor<1, dim>> m_solution_grad_phasefield_cell;
    std::vector<double>         m_phasefield_previous_step_cell;

    FEValues<dim> m_fe_values_u;
    FEValues<dim> m_fe_values_d;

    const double m_delta_time;


    ScratchData_UQPH(const FiniteElement<dim> &fe_cell_u,
                     const FiniteElement<dim> &fe_cell_d,
                     const QGauss<dim>        &qf_cell,
                     const UpdateFlags         uf_cell,
                     const Vector<double>     &solution_total_u,
                     const Vector<double>     &solution_total_d,
                     const Vector<double>     &solution_previous_d,
                     const double              delta_time)
      : m_solution_u_UQPH(solution_total_u)
      , m_solution_d_UQPH(solution_total_d)
      , m_solution_previous_d_UQPH(solution_previous_d)
      , m_solution_symm_grads_u_cell(qf_cell.size())
      , m_solution_values_phasefield_cell(qf_cell.size())
      , m_solution_grad_phasefield_cell(qf_cell.size())
      , m_phasefield_previous_step_cell(qf_cell.size())
      , m_fe_values_u(fe_cell_u, qf_cell, uf_cell)
      , m_fe_values_d(fe_cell_d, qf_cell, uf_cell)
      , m_delta_time(delta_time)
    {}

    ScratchData_UQPH(const ScratchData_UQPH &rhs)
      : m_solution_u_UQPH(rhs.m_solution_u_UQPH)
      , m_solution_d_UQPH(rhs.m_solution_d_UQPH)
      , m_solution_previous_d_UQPH(rhs.m_solution_previous_d_UQPH)
      , m_solution_symm_grads_u_cell(rhs.m_solution_symm_grads_u_cell)
      , m_solution_values_phasefield_cell(rhs.m_solution_values_phasefield_cell)
      , m_solution_grad_phasefield_cell(rhs.m_solution_grad_phasefield_cell)
      , m_phasefield_previous_step_cell(rhs.m_phasefield_previous_step_cell)
      , m_fe_values_u(rhs.m_fe_values_u.get_fe(),
                      rhs.m_fe_values_u.get_quadrature(),
                      rhs.m_fe_values_u.get_update_flags())
      , m_fe_values_d(rhs.m_fe_values_d.get_fe(),
                      rhs.m_fe_values_d.get_quadrature(),
                      rhs.m_fe_values_d.get_update_flags())
      , m_delta_time(rhs.m_delta_time)
    {}

    void
    reset()
    {
      const unsigned int n_q_points = m_solution_symm_grads_u_cell.size();
      for (unsigned int q = 0; q < n_q_points; ++q)
        {
          m_solution_symm_grads_u_cell[q]      = 0.0;
          m_solution_values_phasefield_cell[q] = 0.0;
          m_solution_grad_phasefield_cell[q]   = 0.0;
          m_phasefield_previous_step_cell[q]   = 0.0;
        }
    }
  };

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::update_qph_incremental_one_cell(
    const IteratorPair &synchronous_iterators,
    ScratchData_UQPH   &scratch,
    PerTaskData_UQPH & /*data*/)
  {
    scratch.reset();

    scratch.m_fe_values_u.reinit(std::get<0>(*synchronous_iterators));
    scratch.m_fe_values_d.reinit(std::get<1>(*synchronous_iterators));

    const std::vector<std::shared_ptr<PointHistory<dim>>> lqph =
      m_quadrature_point_history.get_data(std::get<0>(*synchronous_iterators));
    Assert(lqph.size() == m_n_q_points, ExcInternalError());

    const FEValuesExtractors::Vector displacements(0);

    scratch.m_fe_values_u[displacements].get_function_symmetric_gradients(
      scratch.m_solution_u_UQPH, scratch.m_solution_symm_grads_u_cell);

    scratch.m_fe_values_d.get_function_values(
      scratch.m_solution_d_UQPH, scratch.m_solution_values_phasefield_cell);
    scratch.m_fe_values_d.get_function_gradients(
      scratch.m_solution_d_UQPH, scratch.m_solution_grad_phasefield_cell);
    scratch.m_fe_values_d.get_function_values(
      scratch.m_solution_previous_d_UQPH,
      scratch.m_phasefield_previous_step_cell);

    for (const unsigned int q_point :
         scratch.m_fe_values_u.quadrature_point_indices())
      lqph[q_point]->update_field_values(
        scratch.m_solution_symm_grads_u_cell[q_point],
        scratch.m_solution_values_phasefield_cell[q_point],
        scratch.m_solution_grad_phasefield_cell[q_point],
        scratch.m_phasefield_previous_step_cell[q_point],
        scratch.m_delta_time,
        m_material_model_settings);
  }

  // constructor has no return type
  template <int dim>
  PhaseFieldSplitSolve<dim>::PhaseFieldSplitSolve(const std::string &input_file)
    : m_parameters(input_file)
    , m_triangulation(Triangulation<dim>::maximum_smoothing)
    , m_time(m_parameters.m_end_time)
    , m_logfile(m_parameters.m_logfile_name,
                m_parameters.m_restart_file.empty() ? std::ios::out :
                                                      std::ios::app)
    , m_timer(m_logfile, TimerOutput::summary, TimerOutput::wall_times)
    , m_dof_handler_u(m_triangulation)
    , m_dof_handler_d(m_triangulation)
    , m_fe_u(FE_Q<dim>(m_parameters.m_poly_degree),
             dim) // displacement
    , m_fe_d(FE_Q<dim>(m_parameters.m_poly_degree),
             1) // phase-field
    , m_qf_cell(m_parameters.m_quad_order)
    , m_qf_face(m_parameters.m_quad_order)
    , m_n_q_points(m_qf_cell.size())
    , m_vol_reference(0.0)
  {}

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_grid()
  {
    // main() picks the template from the same entry; a mismatch would mean
    // a different file or a programming error
    AssertThrow(m_parameters.m_dimension == dim,
                ExcMessage("Problem/Dimension in the parameter file does not "
                           "match the dimension the solver was built for."));

    if (m_parameters.m_scenario == 1)
      make_grid_case_1();
    else if (m_parameters.m_scenario == 2)
      make_grid_case_2();
    else if (m_parameters.m_scenario == 3)
      make_grid_case_3();
    else if (m_parameters.m_scenario == 4)
      make_grid_case_4();
    else
      AssertThrow(false, ExcMessage("The scenario has not been implemented!"));

    // a boundary load on an id that is not in the mesh would act nowhere
    const auto check_boundary_id = [&](const int          load_id,
                                       const std::string &entry) {
      const std::vector<types::boundary_id> ids =
        m_triangulation.get_boundary_ids();
      std::string id_list;
      for (const types::boundary_id id : ids)
        id_list += (id_list.empty() ? "" : ", ") + std::to_string(id);
      AssertThrow(std::find(ids.begin(),
                            ids.end(),
                            static_cast<types::boundary_id>(load_id)) !=
                    ids.end(),
                  ExcMessage(entry + " " + std::to_string(load_id) +
                             " does not exist in the mesh (boundary ids: " +
                             id_list + ")."));
    };
    if (surface_traction_active())
      check_boundary_id(m_parameters.m_surface_traction_id,
                        "Surface traction boundary id");

    std::ofstream out(vtu_output_path("original_mesh.vtu"));
    GridOut       grid_out;
    grid_out.write_vtu(m_triangulation, out);

    m_vol_reference = GridTools::volume(m_triangulation);
    log_key_value("Reference volume", m_vol_reference);
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_grid_case_1()
  {
    m_logfile << "  Mesh" << std::endl;
    log_key_value("Scenario", "1, 1-D bar (structured)");

    AssertThrow(dim == 2, ExcMessage("The dimension has to be 2D!"));

    const double length = 200.0;
    const double width  = 1.0;
    const double h_size = 0.1;

    std::vector<unsigned int> repetitions(dim, 1);
    repetitions[0] = length / h_size;
    repetitions[1] = width / h_size;

    GridGenerator::subdivided_hyper_rectangle(m_triangulation,
                                              repetitions,
                                              Point<dim>(0.0, 0.0),
                                              Point<dim>(length, width));

    for (const auto &cell : m_triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        {
          if (face->at_boundary() == true)
            {
              if ((std::fabs(face->center()[0] - 0.0) < 1.0e-9))
                face->set_boundary_id(0);
              else if ((std::fabs(face->center()[0] - length) < 1.0e-9))
                face->set_boundary_id(1);
              else if ((std::fabs(face->center()[1] - 0.0) < 1.0e-9))
                face->set_boundary_id(2);
              else if ((std::fabs(face->center()[1] - width) < 1.0e-9))
                face->set_boundary_id(3);
              else
                face->set_boundary_id(4);
            }
        }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_grid_case_2()
  {
    m_logfile << "  Mesh" << std::endl;
    log_key_value("Scenario", "2, Square tension (structured)");

    AssertThrow(dim == 2, ExcMessage("The dimension has to be 2D!"));

    GridIn<dim> gridin;
    gridin.attach_triangulation(m_triangulation);
    std::ifstream f("square_tension_structured.msh");
    gridin.read_msh(f);

    for (const auto &cell : m_triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        {
          if (face->at_boundary() == true)
            {
              if (std::fabs(face->center()[1] - 0.0) < 1.0e-9)
                face->set_boundary_id(0);
              else if (std::fabs(face->center()[1] - 1.0) < 1.0e-9)
                face->set_boundary_id(1);
              else
                face->set_boundary_id(2);
            }
        }

    m_triangulation.refine_global(m_parameters.m_global_refine_times);

    if (m_parameters.m_refinement_strategy == RefinementStrategy::pre_refine)
      {
        unsigned int material_id;
        double       length_scale;
        for (unsigned int i = 0; i < m_parameters.m_local_prerefine_times; i++)
          {
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if ((std::fabs(cell->center()[1] - 0.5) < 0.025) &&
                    (cell->center()[0] > 0.475))
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      cell->set_refine_flag();
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else if (m_parameters.m_refinement_strategy ==
             RefinementStrategy::adaptive_refine)
      {
        unsigned int material_id;
        double       length_scale;
        bool         initiation_point_refine_unfinished = true;
        while (initiation_point_refine_unfinished)
          {
            initiation_point_refine_unfinished = false;
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if (std::fabs(cell->center()[0] - 0.5) < 0.025 &&
                    std::fabs(cell->center()[1] - 0.5) < 0.025)
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      {
                        cell->set_refine_flag();
                        initiation_point_refine_unfinished = true;
                      }
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else
      {
        AssertThrow(false,
                    ExcMessage(
                      "Selected mesh refinement strategy not implemented!"));
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_grid_case_3()
  {
    m_logfile << "  Mesh" << std::endl;
    log_key_value("Scenario", "3, Square shear (structured)");

    AssertThrow(dim == 2, ExcMessage("The dimension has to be 2D!"));

    GridIn<dim> gridin;
    gridin.attach_triangulation(m_triangulation);
    std::ifstream f("square_shear_structured.msh");
    AssertThrow(f, ExcMessage("Cannot open square_shear_structured.msh"));
    gridin.read_msh(f);

    for (const auto &cell : m_triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        {
          if (face->at_boundary() == true)
            {
              if (std::fabs(face->center()[1] - 0.0) < 1.0e-9)
                face->set_boundary_id(0);
              else if (std::fabs(face->center()[1] - 1.0) < 1.0e-9)
                face->set_boundary_id(1);
              else if ((std::fabs(face->center()[0] - 0.0) < 1.0e-9) ||
                       (std::fabs(face->center()[0] - 1.0) < 1.0e-9))
                face->set_boundary_id(2);
              else
                face->set_boundary_id(3);
            }
        }

    m_triangulation.refine_global(m_parameters.m_global_refine_times);

    if (m_parameters.m_refinement_strategy == RefinementStrategy::pre_refine)
      {
        unsigned int material_id;
        double       length_scale;
        for (unsigned int i = 0; i < m_parameters.m_local_prerefine_times; i++)
          {
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if ((cell->center()[0] > 0.475) && (cell->center()[1] < 0.525))
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      cell->set_refine_flag();
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else if (m_parameters.m_refinement_strategy ==
             RefinementStrategy::adaptive_refine)
      {
        unsigned int material_id;
        double       length_scale;
        bool         initiation_point_refine_unfinished = true;
        while (initiation_point_refine_unfinished)
          {
            initiation_point_refine_unfinished = false;
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if (std::fabs(cell->center()[0] - 0.5) < 0.025 &&
                    cell->center()[1] < 0.5 && cell->center()[1] > 0.475)
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      {
                        cell->set_refine_flag();
                        initiation_point_refine_unfinished = true;
                      }
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else
      {
        AssertThrow(false,
                    ExcMessage(
                      "Selected mesh refinement strategy not implemented!"));
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_grid_case_4()
  {
    m_logfile << "  Mesh" << std::endl;
    log_key_value("Scenario", "4, L-shape bending (2D structured)");

    AssertThrow(dim == 2, ExcMessage("The dimension has to be 2D!"));

    GridIn<dim> gridin;
    gridin.attach_triangulation(m_triangulation);
    std::ifstream f("L-Shape.msh");
    AssertThrow(f, ExcMessage("Cannot open L-Shape.msh"));
    gridin.read_msh(f);

    for (const auto &cell : m_triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        {
          if (face->at_boundary() == true)
            {
              if (std::fabs(face->center()[1] - 0.0) < 1.0e-9)
                face->set_boundary_id(0);
              else
                face->set_boundary_id(1);
            }
        }

    m_triangulation.refine_global(m_parameters.m_global_refine_times);

    if (m_parameters.m_refinement_strategy == RefinementStrategy::pre_refine)
      {
        unsigned int material_id;
        double       length_scale;
        for (unsigned int i = 0; i < m_parameters.m_local_prerefine_times; i++)
          {
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if ((cell->center()[1] > 242.0) &&
                    (cell->center()[1] < 312.5) && (cell->center()[0] < 258.0))
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      cell->set_refine_flag();
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else if (m_parameters.m_refinement_strategy ==
             RefinementStrategy::adaptive_refine)
      {
        unsigned int material_id;
        double       length_scale;
        bool         initiation_point_refine_unfinished = true;
        while (initiation_point_refine_unfinished)
          {
            initiation_point_refine_unfinished = false;
            for (const auto &cell : m_triangulation.active_cell_iterators())
              {
                if ((cell->center()[0] - 250) < 0.0 &&
                    (cell->center()[0] - 240) > 0.0 &&
                    std::fabs(cell->center()[1] - 250) < 10.0)
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (std::sqrt(cell->measure()) >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      {
                        cell->set_refine_flag();
                        initiation_point_refine_unfinished = true;
                      }
                  }
              }
            m_triangulation.execute_coarsening_and_refinement();
          }
      }
    else
      {
        AssertThrow(false,
                    ExcMessage(
                      "Selected mesh refinement strategy not implemented!"));
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::setup_system()
  {
    TimerOutput::Scope timer_section(m_timer, "Setup system");

    // mechanical problem
    setup_system_u();

    // phasefield problem
    setup_system_d();

    log_key_value("Active cells", m_triangulation.n_active_cells());
    log_key_value("Vertices", m_triangulation.n_used_vertices());
    log_key_value("Active faces", m_triangulation.n_active_faces());
    log_key_value("DoFs u, d (total)",
                  std::to_string(m_dof_handler_u.n_dofs()) + ", " +
                    std::to_string(m_dof_handler_d.n_dofs()) + " (" +
                    std::to_string(m_dof_handler_u.n_dofs() +
                                   m_dof_handler_d.n_dofs()) +
                    ")");

    setup_qph();
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::setup_system_d()
  {
    m_dof_handler_d.distribute_dofs(m_fe_d);
    m_solution_d.reinit(m_dof_handler_d.n_dofs());
    m_system_rhs_d.reinit(m_dof_handler_d.n_dofs());

    m_constraints_d.clear();
    DoFTools::make_hanging_node_constraints(m_dof_handler_d, m_constraints_d);
    m_constraints_d.close();

    m_hanging_node_constraints_d.clear();
    DoFTools::make_hanging_node_constraints(m_dof_handler_d,
                                            m_hanging_node_constraints_d);
    m_hanging_node_constraints_d.close();

    DynamicSparsityPattern dsp(m_dof_handler_d.n_dofs(),
                               m_dof_handler_d.n_dofs());
    DoFTools::make_sparsity_pattern(m_dof_handler_d,
                                    dsp,
                                    m_constraints_d,
                                    /*keep_constrained_dofs = */ false);
    m_sparsity_pattern_d.copy_from(dsp);

    m_tangent_matrix_d.reinit(m_sparsity_pattern_d);

    // the sparsity pattern changed: discard the stored orderings
    m_direct_solver_d.reset();
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::setup_system_u()
  {
    m_dof_handler_u.distribute_dofs(m_fe_u);
    m_solution_u.reinit(m_dof_handler_u.n_dofs());
    m_system_rhs_u.reinit(m_dof_handler_u.n_dofs());

    m_constraints_u.clear();
    DoFTools::make_hanging_node_constraints(m_dof_handler_u, m_constraints_u);
    m_constraints_u.close();

    DynamicSparsityPattern dsp(m_dof_handler_u.n_dofs(),
                               m_dof_handler_u.n_dofs());
    DoFTools::make_sparsity_pattern(m_dof_handler_u,
                                    dsp,
                                    m_constraints_u,
                                    /*keep_constrained_dofs = */ false);
    m_sparsity_pattern_u.copy_from(dsp);

    m_tangent_matrix_u.reinit(m_sparsity_pattern_u);

    // the sparsity pattern changed: discard the stored orderings
    m_direct_solver_u.reset();
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_constraints_u(const unsigned int it_nr,
                                                const unsigned int itr_stagger)
  {
    // The staggered iteration starts from 1
    const bool apply_dirichlet_bc = ((it_nr == 0) && (itr_stagger == 1));

    if ((it_nr > 1) || (itr_stagger > 1))
      {
        return;
      }

    if (apply_dirichlet_bc)
      {
        m_constraints_u.clear();
        DoFTools::make_hanging_node_constraints(m_dof_handler_u,
                                                m_constraints_u);

        const FEValuesExtractors::Scalar x_displacement(0);
        const FEValuesExtractors::Scalar y_displacement(1);
        const FEValuesExtractors::Scalar z_displacement(dim - 1);

        if (m_parameters.m_scenario == 1)
          {
            // Dirichlet B.C. left surface (x = 0)
            const int boundary_id_left_surface = 0;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_left_surface,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u,
              m_fe_u.component_mask(x_displacement));

            const int    boundary_id_right_surface = 1;
            const double time_inc                  = m_time.get_delta_t();
            double       disp_magnitude            = m_time.get_magnitude();
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_right_surface,
              Functions::ConstantFunction<dim>(disp_magnitude * time_inc, dim),
              m_constraints_u,
              m_fe_u.component_mask(x_displacement));

            typename Triangulation<dim>::active_vertex_iterator vertex_itr;
            vertex_itr = m_triangulation.begin_active_vertex();
            std::vector<types::global_dof_index> node_leftbottom(
              m_fe_u.dofs_per_vertex);
            std::vector<types::global_dof_index> node_rightbottom(
              m_fe_u.dofs_per_vertex);

            for (; vertex_itr != m_triangulation.end_vertex(); ++vertex_itr)
              {
                if ((std::fabs(vertex_itr->vertex()[0] - 0.0) < 1.0e-9) &&
                    (std::fabs(vertex_itr->vertex()[1] - 0.0) < 1.0e-9))
                  {
                    node_leftbottom =
                      usr_utilities::get_vertex_dofs(vertex_itr,
                                                     m_dof_handler_u);
                  }
                if ((std::fabs(vertex_itr->vertex()[0] - 200.0) < 1.0e-9) &&
                    (std::fabs(vertex_itr->vertex()[1] - 0.0) < 1.0e-9))
                  {
                    node_rightbottom =
                      usr_utilities::get_vertex_dofs(vertex_itr,
                                                     m_dof_handler_u);
                  }
              }
            m_constraints_u.add_line(node_leftbottom[0]);
            m_constraints_u.set_inhomogeneity(node_leftbottom[0], 0.0);

            m_constraints_u.add_line(node_leftbottom[1]);
            m_constraints_u.set_inhomogeneity(node_leftbottom[1], 0.0);

            m_constraints_u.add_line(node_rightbottom[1]);
            m_constraints_u.set_inhomogeneity(node_rightbottom[1], 0.0);
          }
        else if (m_parameters.m_scenario == 2)
          {
            // Dirichlet B,C. bottom surface
            const int boundary_id_bottom_surface = 0;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_bottom_surface,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u,
              m_fe_u.component_mask(y_displacement));

            typename Triangulation<dim>::active_vertex_iterator vertex_itr;
            vertex_itr = m_triangulation.begin_active_vertex();
            std::vector<types::global_dof_index> node_xy(
              m_fe_u.dofs_per_vertex);

            for (; vertex_itr != m_triangulation.end_vertex(); ++vertex_itr)
              {
                if ((std::fabs(vertex_itr->vertex()[0] - 0.0) < 1.0e-9) &&
                    (std::fabs(vertex_itr->vertex()[1] - 0.0) < 1.0e-9))
                  {
                    node_xy = usr_utilities::get_vertex_dofs(vertex_itr,
                                                             m_dof_handler_u);
                  }
              }
            m_constraints_u.add_line(node_xy[0]);
            m_constraints_u.set_inhomogeneity(node_xy[0], 0.0);

            m_constraints_u.add_line(node_xy[1]);
            m_constraints_u.set_inhomogeneity(node_xy[1], 0.0);

            const int    boundary_id_top_surface = 1;
            const double time_inc                = m_time.get_delta_t();
            double       disp_magnitude          = m_time.get_magnitude();
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_top_surface,
              Functions::ConstantFunction<dim>(disp_magnitude * time_inc, dim),
              m_constraints_u,
              m_fe_u.component_mask(y_displacement));
          }
        else if (m_parameters.m_scenario == 3)
          {
            // bottom surface fixed
            const int boundary_id_bottom_surface = 0;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_bottom_surface,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u);

            // top surface: u_y = 0, u_x prescribed (shear)
            const int boundary_id_top_surface = 1;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_top_surface,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u,
              m_fe_u.component_mask(y_displacement));

            const double time_inc       = m_time.get_delta_t();
            double       disp_magnitude = m_time.get_magnitude();
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_top_surface,
              Functions::ConstantFunction<dim>(disp_magnitude * time_inc, dim),
              m_constraints_u,
              m_fe_u.component_mask(x_displacement));

            // left and right surfaces: u_y = 0
            const int boundary_id_side_surfaces = 2;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_side_surfaces,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u,
              m_fe_u.component_mask(y_displacement));
          }
        else if (m_parameters.m_scenario == 4)
          {
            // bottom surface fixed
            const int boundary_id_bottom_surface = 0;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_u,
              boundary_id_bottom_surface,
              Functions::ZeroFunction<dim>(dim),
              m_constraints_u);

            // u_y prescribed at the vertex (470, 250)
            bool found_load_vertex = false;
            for (auto vertex_itr = m_triangulation.begin_active_vertex();
                 vertex_itr != m_triangulation.end_vertex();
                 ++vertex_itr)
              {
                if ((std::fabs(vertex_itr->vertex()[0] - 470.0) < 1.0e-9) &&
                    (std::fabs(vertex_itr->vertex()[1] - 250.0) < 1.0e-9))
                  {
                    const std::vector<types::global_dof_index>
                      node_disp_control =
                        usr_utilities::get_vertex_dofs(vertex_itr,
                                                       m_dof_handler_u);
                    const double time_inc       = m_time.get_delta_t();
                    const double disp_magnitude = m_time.get_magnitude();

                    m_constraints_u.add_line(node_disp_control[1]);
                    m_constraints_u.set_inhomogeneity(node_disp_control[1],
                                                      disp_magnitude *
                                                        time_inc);
                    found_load_vertex = true;
                  }
              }
            AssertThrow(found_load_vertex,
                        ExcMessage("Scenario 4: the mesh has no vertex at "
                                   "(470, 250), where the displacement is "
                                   "applied."));
          }
        else
          AssertThrow(false,
                      ExcMessage("The scenario has not been implemented!"));
      }
    else // inhomogeneous constraints
      {
        if (m_constraints_u.has_inhomogeneities())
          {
            AffineConstraints<double> homogeneous_constraints(m_constraints_u);
            for (unsigned int dof = 0; dof != m_dof_handler_u.n_dofs(); ++dof)
              if (homogeneous_constraints.is_inhomogeneously_constrained(dof))
                homogeneous_constraints.set_inhomogeneity(dof, 0.0);
            m_constraints_u.clear();
            m_constraints_u.copy_from(homogeneous_constraints);
          }
      }
    m_constraints_u.close();

    // the Dirichlet boundary ids do not change between time steps
    if (apply_dirichlet_bc && m_time.get_timestep() == 1 &&
        surface_traction_active())
      check_surface_traction_constraints();
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::check_surface_traction_constraints()
  {
    // The normal traction t = value * n loads only the components c with
    // n_c != 0. A Dirichlet condition on such a component takes the traction
    // into the reaction force instead of the body. Stop if this holds for
    // every DoF of a loaded component on the traction boundary, report it if
    // it holds for some (e.g. pin points). Dirichlet DoFs are constrained
    // lines without entries after close() (hanging-node lines have entries).
    const types::boundary_id traction_id =
      static_cast<types::boundary_id>(m_parameters.m_surface_traction_id);

    FEFaceValues<dim> fe_face_values(m_fe_u, m_qf_face, update_normal_vectors);
    std::array<std::set<types::global_dof_index>, dim> loaded_dofs;
    std::array<std::set<types::global_dof_index>, dim> dirichlet_dofs;
    std::vector<types::global_dof_index> face_dofs(m_fe_u.n_dofs_per_face());

    for (const auto &cell : m_dof_handler_u.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == traction_id)
          {
            fe_face_values.reinit(cell, f);
            std::array<bool, dim> loaded{};
            for (const unsigned int q :
                 fe_face_values.quadrature_point_indices())
              for (unsigned int c = 0; c < dim; ++c)
                if (std::fabs(fe_face_values.normal_vector(q)[c]) > 1.0e-12)
                  loaded[c] = true;

            cell->face(f)->get_dof_indices(face_dofs);
            for (unsigned int i = 0; i < face_dofs.size(); ++i)
              {
                const unsigned int c =
                  m_fe_u.face_system_to_component_index(i, f).first;
                if (!loaded[c])
                  continue;
                loaded_dofs[c].insert(face_dofs[i]);
                const auto *entries =
                  m_constraints_u.get_constraint_entries(face_dofs[i]);
                if (entries != nullptr && entries->empty())
                  dirichlet_dofs[c].insert(face_dofs[i]);
              }
          }

    const std::array<const char *, 3> component_name{{"x", "y", "z"}};
    for (unsigned int c = 0; c < dim; ++c)
      {
        if (loaded_dofs[c].empty() || dirichlet_dofs[c].empty())
          continue;
        const std::string boundary_text =
          "Surface traction boundary " +
          std::to_string(m_parameters.m_surface_traction_id) + ": ";
        AssertThrow(dirichlet_dofs[c].size() < loaded_dofs[c].size(),
                    ExcMessage(boundary_text + "the normal traction acts in " +
                               component_name[c] + ", but every " +
                               component_name[c] +
                               " DoF on this boundary has a Dirichlet "
                               "condition; the traction would only change "
                               "the reaction force."));
        std::ostringstream note;
        note << "  " << boundary_text << dirichlet_dofs[c].size() << " of "
             << loaded_dofs[c].size() << " " << component_name[c]
             << " DoFs have a Dirichlet condition (the traction there "
                "goes into the reaction force)"
             << std::endl;
        m_boundary_load_note += note.str();
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::make_constraints_d(const unsigned int it_nr,
                                                const unsigned int itr_stagger)
  {
    // The staggered iteration starts from 1
    const bool apply_dirichlet_bc = ((it_nr == 0) && (itr_stagger == 1));

    if ((it_nr > 1) || (itr_stagger > 1))
      {
        // m_logfile << " --- " << std::flush;
        return;
      }

    if (apply_dirichlet_bc)
      {
        m_constraints_d.clear();
        DoFTools::make_hanging_node_constraints(m_dof_handler_d,
                                                m_constraints_d);

        if (m_parameters.m_scenario == 1)
          {
            // Dirichlet B.C. left surface (x = 0)
            const int boundary_id_left_surface = 0;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_d,
              boundary_id_left_surface,
              Functions::ZeroFunction<dim>(),
              m_constraints_d);

            const int boundary_id_right_surface = 1;
            VectorTools::interpolate_boundary_values(
              m_dof_handler_d,
              boundary_id_right_surface,
              Functions::ZeroFunction<dim>(),
              m_constraints_d);
          }
      }
    else // inhomogeneous constraints
      {
        if (m_constraints_d.has_inhomogeneities())
          {
            AffineConstraints<double> homogeneous_constraints(m_constraints_d);
            for (unsigned int dof = 0; dof != m_dof_handler_d.n_dofs(); ++dof)
              if (homogeneous_constraints.is_inhomogeneously_constrained(dof))
                homogeneous_constraints.set_inhomogeneity(dof, 0.0);

            m_constraints_d.clear();
            m_constraints_d.copy_from(homogeneous_constraints);
          }
      }
    m_constraints_d.close();
  }

  template <int dim>
  bool
  PhaseFieldSplitSolve<dim>::local_refine_and_solution_transfer()
  {
    bool mesh_is_same     = true;
    bool cell_refine_flag = true;

    unsigned int material_id;
    double       length_scale;
    double       cell_length;
    while (cell_refine_flag)
      {
        cell_refine_flag = false;

        std::vector<types::global_dof_index> local_dof_indices(
          m_fe_d.dofs_per_cell);
        for (const auto &cell : m_dof_handler_d.active_cell_iterators())
          {
            cell->get_dof_indices(local_dof_indices);

            for (unsigned int i = 0; i < m_fe_d.dofs_per_cell; ++i)
              {
                if (m_solution_d(local_dof_indices[i]) >
                    m_parameters.m_phasefield_refine_threshold)
                  {
                    material_id = cell->material_id();
                    length_scale =
                      material_parameters(material_id).length_scale;
                    if (dim == 2)
                      cell_length = std::sqrt(cell->measure());
                    else
                      cell_length = std::cbrt(cell->measure());
                    if (cell_length >
                        length_scale * m_parameters.m_allowed_max_h_l_ratio)
                      {
                        if (cell->level() <
                            m_parameters.m_max_allowed_refinement_level)
                          {
                            cell->set_refine_flag();
                            break;
                          }
                      }
                  }
              }
          }

        for (const auto &cell : m_dof_handler_d.active_cell_iterators())
          {
            if (cell->refine_flag_set())
              {
                cell_refine_flag = true;
                break;
              }
          }

        // if any cell is refined, we need to project the solution
        // to the newly refined mesh
        if (cell_refine_flag)
          {
            mesh_is_same = false;

            std::vector<Vector<double>> old_solutions_d(2);
            old_solutions_d[0] = m_solution_d;
            old_solutions_d[1] = m_solution_previous_d;

            // history variable field L2 projection
            DoFHandler<dim> dof_handler_L2(m_triangulation);
            FE_DGQ<dim>     fe_L2(
              m_parameters.m_poly_degree); // Discontinuous Galerkin
            dof_handler_L2.distribute_dofs(fe_L2);
            AffineConstraints<double> constraints;
            constraints.clear();
            // Since we use discontinuous Lagrange polynomials as shape
            // functions we don't need to worry about enforcing continuity of
            // the history variable at hanging nodes.
            // DoFTools::make_hanging_node_constraints(dof_handler_L2,
            // constraints);
            constraints.close();

            Vector<double> old_history_variable_field_L2;
            old_history_variable_field_L2.reinit(dof_handler_L2.n_dofs());

            MappingQ<dim> mapping(m_parameters.m_poly_degree + 1);
            VectorTools::project(
              mapping,
              dof_handler_L2,
              constraints,
              m_qf_cell,
              [&](const typename DoFHandler<dim>::active_cell_iterator &cell,
                  const unsigned int q) -> double {
                return m_quadrature_point_history.get_data(cell)[q]
                  ->get_history_max_positive_strain_energy();
              },
              old_history_variable_field_L2);

            m_triangulation.prepare_coarsening_and_refinement();
            SolutionTransfer<dim, Vector<double>> solution_transfer_u(
              m_dof_handler_u);
            solution_transfer_u.prepare_for_coarsening_and_refinement(
              m_solution_previous_u);
            SolutionTransfer<dim, Vector<double>> solution_transfer_d(
              m_dof_handler_d);
            solution_transfer_d.prepare_for_coarsening_and_refinement(
              old_solutions_d);
            SolutionTransfer<dim, Vector<double>>
              solution_transfer_history_variable(dof_handler_L2);
            solution_transfer_history_variable
              .prepare_for_coarsening_and_refinement(
                old_history_variable_field_L2);
            m_triangulation.execute_coarsening_and_refinement();

            setup_system();

            dof_handler_L2.distribute_dofs(fe_L2);
            constraints.clear();
            // Since we use discontinuous Lagrange polynomials as shape
            // functions we don't need to worry about enforcing continuity of
            // the history variable at hanging nodes.
            // DoFTools::make_hanging_node_constraints(dof_handler_L2,
            // constraints);
            constraints.close();

            Vector<double> tmp_solution_previous_u;
            tmp_solution_previous_u.reinit(m_dof_handler_u.n_dofs());
            std::vector<Vector<double>> tmp_solutions_d(2);
            tmp_solutions_d[0].reinit(m_dof_handler_d.n_dofs());
            tmp_solutions_d[1].reinit(m_dof_handler_d.n_dofs());

            Vector<double> new_history_variable_field_L2;
            new_history_variable_field_L2.reinit(dof_handler_L2.n_dofs());

#if DEAL_II_VERSION_GTE(9, 7, 0)
            solution_transfer_u.interpolate(tmp_solution_previous_u);
#else
            // If an older version of dealII is used, for example, 9.4.0,
            // interpolate() needs to use the following interface.
            solution_transfer_u.interpolate(m_solution_previous_u,
                                            tmp_solution_previous_u);
#endif

#if DEAL_II_VERSION_GTE(9, 7, 0)
            solution_transfer_d.interpolate(tmp_solutions_d);
#else
            // If an older version of dealII is used, for example, 9.4.0,
            // interpolate() needs to use the following interface.
            solution_transfer_d.interpolate(old_solutions_d, tmp_solutions_d);
#endif

#if DEAL_II_VERSION_GTE(9, 7, 0)
            solution_transfer_history_variable.interpolate(
              new_history_variable_field_L2);
#else
            // If an older version of dealII is used, for example, 9.4.0,
            // interpolate() needs to use the following interface.
            solution_transfer_history_variable.interpolate(
              old_history_variable_field_L2, new_history_variable_field_L2);
#endif

            m_solution_previous_u = tmp_solution_previous_u;

            m_solution_previous_d = tmp_solutions_d[1];
            m_solution_d          = tmp_solutions_d[0];

            // make sure the projected solutions still satisfy
            // hanging node constraints
            m_constraints_u.distribute(m_solution_previous_u);
            m_constraints_d.distribute(m_solution_previous_d);
            m_constraints_d.distribute(m_solution_d);
            // Since we use discontinuous Lagrange polynomials as shape
            // functions we don't need to worry about enforcing continuity of
            // the history variable at hanging nodes.
            // constraints.distribute(new_history_variable_field_L2);

            // new_history_variable_field_L2 contains the history variable
            // projected onto the newly refined mesh
            FEValues<dim> fe_values(fe_L2,
                                    m_qf_cell,
                                    update_values | update_gradients |
                                      update_quadrature_points |
                                      update_JxW_values);

            for (const auto &cell : dof_handler_L2.active_cell_iterators())
              {
                fe_values.reinit(cell);

                const std::vector<std::shared_ptr<PointHistory<dim>>> lqph =
                  m_quadrature_point_history.get_data(cell);

                std::vector<double> history_variable_values_cell(m_n_q_points);

                fe_values.get_function_values(new_history_variable_field_L2,
                                              history_variable_values_cell);

                for (unsigned int q_point :
                     fe_values.quadrature_point_indices())
                  {
                    lqph[q_point]->assign_history_variable(
                      history_variable_values_cell[q_point]);
                  }
              }
          } // if (cell_refine_flag)
      } // while(cell_refine_flag)

    // calculate field variables for newly refined cells
    if (!mesh_is_same)
      {
        m_solution_u = m_solution_previous_u;
        m_solution_d = m_solution_previous_d;

        Vector<double> solution_delta_u(m_dof_handler_u.n_dofs());
        solution_delta_u = 0.0;
        Vector<double> solution_delta_d(m_dof_handler_d.n_dofs());
        solution_delta_d = 0.0;
        update_qph_incremental(solution_delta_u, solution_delta_d);

        m_logfile << "  Field variables updated on the refined mesh"
                  << std::endl;

        // Since we want to map the history variable in the previous time step
        // from the coarse mesh to the refined mesh, we should not update them
        // here. update_history_field_step();
      }

    return mesh_is_same;
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
