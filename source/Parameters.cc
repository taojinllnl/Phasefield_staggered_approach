/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Declaration and parsing of the prm entries

#include "Parameters.h"

#include <deal.II/base/utilities.h>

#include <algorithm>

#include "ConstitutiveFunctions.h"

namespace PhaseField
{
  using namespace dealii;

  void
  MaterialParameters::set_derived_quantities(
    const PhasefieldModel phasefield_model)
  {
    const double E0      = youngs_modulus_3d();
    const double c_alpha = phasefield_coefficient_constant(phasefield_model);

    if (phasefield_model == PhasefieldModel::PFCZM)
      a1 = 4.0 / (c_alpha * length_scale) * gc * E0 /
           (tensile_strength * tensile_strength);
    else if (phasefield_model == PhasefieldModel::AT1_cohesive)
      a1 = 2.0 / (c_alpha * length_scale) * gc * E0 /
           (tensile_strength * tensile_strength);
    else
      a1 = 0.0;

    if (phasefield_model == PhasefieldModel::AT2)
      history_energy_threshold = 0.0;
    else if (phasefield_model == PhasefieldModel::AT1)
      history_energy_threshold = gc / (2 * length_scale * c_alpha);
    else
      history_energy_threshold = tensile_strength * tensile_strength / (2 * E0);
  }

  namespace Parameters
  {
    // the list "Material region ids" (prm must be in subsection "Model");
    // duplicates are an input error
    std::vector<unsigned int>
    parse_material_region_ids(ParameterHandler &prm)
    {
      std::vector<unsigned int> ids;
      for (const std::string &id :
           Utilities::split_string_list(prm.get("Material region ids")))
        ids.push_back(Utilities::string_to_int(id));
      std::vector<unsigned int> sorted_ids = ids;
      std::sort(sorted_ids.begin(), sorted_ids.end());
      AssertThrow(std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) ==
                    sorted_ids.end(),
                  ExcMessage("Material region ids contains duplicates."));
      return ids;
    }

    void
    Problem::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Problem");
      {
        prm.declare_entry("Dimension",
                          "2",
                          Patterns::Integer(2, 3),
                          "Spatial dimension of the problem (2 or 3); read "
                          "by main() before the solver is created");

        prm.declare_entry("Scenario number",
                          "1",
                          Patterns::Integer(0),
                          "Geometry, loading and boundary conditions scenario");

        prm.declare_entry("Plane stress",
                          "no",
                          Patterns::Selection("yes|no"),
                          "If it is 2D, is it plane-stress?");

        prm.declare_entry(
          "Plane stress split",
          "3D",
          Patterns::Selection(selection_pattern<PlaneStressSplit>()),
          "Spectral split for plane stress: in-plane (2D split of the "
          "in-plane strain with lambda* = 2 mu lambda / (lambda + 2 mu)) or "
          "3D (3D split of the strain with eps_zz from sigma_zz = 0)");

        prm.declare_entry(
          "Reaction force boundary id",
          "1",
          Patterns::Integer(),
          "Face id where reaction forces should be calculated "
          "(negative integer means not to calculate reaction force)");

        prm.declare_entry("Body force x component",
                          "0.0",
                          Patterns::Double(),
                          "Body force x-component (N/m^3)");

        prm.declare_entry("Body force y component",
                          "0.0",
                          Patterns::Double(),
                          "Body force y-component (N/m^3)");

        prm.declare_entry("Body force z component",
                          "0.0",
                          Patterns::Double(),
                          "Body force z-component (N/m^3)");

        prm.declare_entry("Surface traction boundary id",
                          "-1",
                          Patterns::Integer(),
                          "Boundary id where the surface normal traction acts "
                          "(negative integer means no surface traction)");

        prm.declare_entry(
          "Surface normal traction",
          "0.0",
          Patterns::Double(),
          "Surface traction t = value * n (n outward normal, positive value = "
          "tension), dead load on the reference configuration");

        prm.declare_entry(
          "Surface traction ramp",
          "linear",
          Patterns::Selection(selection_pattern<LoadRamp>()),
          "Load history of the surface traction: linear (value * t / t_end) "
          "or constant (full value from the first step)");
      }
      prm.leave_subsection();
    }

    void
    Problem::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Problem");
      {
        m_dimension    = prm.get_integer("Dimension");
        m_scenario     = prm.get_integer("Scenario number");
        m_plane_stress = prm.get_bool("Plane stress");
        m_plane_stress_split =
          parse_selection<PlaneStressSplit>(prm.get("Plane stress split"));
        m_reaction_force_face_id =
          prm.get_integer("Reaction force boundary id");
        m_x_component         = prm.get_double("Body force x component");
        m_y_component         = prm.get_double("Body force y component");
        m_z_component         = prm.get_double("Body force z component");
        m_surface_traction_id = prm.get_integer("Surface traction boundary id");
        m_surface_normal_traction = prm.get_double("Surface normal traction");
        m_surface_traction_ramp =
          parse_selection<LoadRamp>(prm.get("Surface traction ramp"));
      }
      prm.leave_subsection();
    }

    void
    Model::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Model");
      {
        prm.declare_entry("Phase-field model",
                          "AT2",
                          Patterns::Selection(
                            selection_pattern<PhasefieldModel>()),
                          "Type of phase-field model");

        prm.declare_entry(
          "Material region ids",
          "0",
          Patterns::List(Patterns::Integer(0, 254), 1),
          "Comma-separated list of the material ids of the mesh. Each id "
          "needs its own subsection \"Material region <id>\" with the "
          "material data (in this file or in a file read with an include "
          "statement)",
          /*has_to_be_set=*/true);
      }
      prm.leave_subsection();
    }

    void
    Model::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Model");
      {
        m_phasefield_model =
          parse_selection<PhasefieldModel>(prm.get("Phase-field model"));
        m_material_region_ids = parse_material_region_ids(prm);
      }
      prm.leave_subsection();
    }

    void
    TimeInfo::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Time");
      {
        prm.declare_entry(
          "Time intervals",
          "1.0, 0.1, 1.0",
          Patterns::List(Patterns::List(Patterns::Double(), 3, 3, ","),
                         1,
                         Patterns::List::max_int_value,
                         ";"),
          "Time intervals separated by \";\", each given as: end time, time "
          "step size, load rate (rate of the applied displacement of the "
          "scenario per unit time). The first interval starts at 0, each "
          "further one at the end of the previous one; the simulation ends "
          "at the end of the last interval.");
      }
      prm.leave_subsection();
    }

    void
    TimeInfo::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Time");
      {
        m_time_table.clear();
        double start = 0.0;
        for (const std::string &interval :
             Utilities::split_string_list(prm.get("Time intervals"), ";"))
          {
            const std::vector<double> values = Utilities::string_to_double(
              Utilities::split_string_list(interval, ","));
            const double end = values[0], delta_t = values[1],
                         load_rate  = values[2];
            const std::string where = " (time interval " +
                                      std::to_string(m_time_table.size() + 1) +
                                      " of \"Time intervals\")";
            AssertThrow(end > start,
                        ExcMessage("The end time must be larger than the "
                                   "start time, i.e. the end of the previous "
                                   "interval or 0" +
                                   where + "."));
            AssertThrow(delta_t > 0.0 && delta_t <= end - start,
                        ExcMessage("The time step size must be positive and "
                                   "at most the length of the interval" +
                                   where + "."));
            m_time_table.push_back({{start, end, delta_t, load_rate}});
            start = end;
          }
        m_end_time = m_time_table.back()[1];
      }
      prm.leave_subsection();
    }

    void
    FESystem::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Finite element system");
      {
        prm.declare_entry("Polynomial degree",
                          "1",
                          Patterns::Integer(0),
                          "Phase field polynomial order");

        prm.declare_entry("Quadrature order",
                          "2",
                          Patterns::Integer(0),
                          "Gauss quadrature order");
      }
      prm.leave_subsection();
    }

    void
    FESystem::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Finite element system");
      {
        m_poly_degree = prm.get_integer("Polynomial degree");
        m_quad_order  = prm.get_integer("Quadrature order");
      }
      prm.leave_subsection();
    }

    void
    MeshRefinement::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Mesh refinement");
      {
        prm.declare_entry(
          "Strategy",
          "pre-refine",
          Patterns::Selection(selection_pattern<RefinementStrategy>()),
          "Mesh refinement strategy: pre-refine or adaptive-refine");

        prm.declare_entry(
          "Global refinements",
          "0",
          Patterns::Integer(0),
          "Number of global refinements (across the entire domain)");

        prm.declare_entry(
          "Local pre-refinements",
          "0",
          Patterns::Integer(0),
          "Local pre-refinement times (assume crack path is known a priori), "
          "only refine along the crack path.");

        prm.declare_entry(
          "Max adaptive refinements per step",
          "100",
          Patterns::Integer(0),
          "Maximum number of adaptive refinement times allowed in each step");

        prm.declare_entry("Max allowed refinement level",
                          "100",
                          Patterns::Integer(0),
                          "Maximum allowed cell refinement level");

        prm.declare_entry("Phase-field threshold",
                          "0.8",
                          Patterns::Double(),
                          "Cells with a nodal phase-field value above this "
                          "threshold are refined (adaptive refinement)");

        prm.declare_entry(
          "Max h/l ratio",
          "0.25",
          Patterns::Double(),
          "Allowed maximum ratio between mesh size h and length scale l");
      }
      prm.leave_subsection();
    }

    void
    MeshRefinement::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Mesh refinement");
      {
        m_refinement_strategy =
          parse_selection<RefinementStrategy>(prm.get("Strategy"));
        m_global_refine_times   = prm.get_integer("Global refinements");
        m_local_prerefine_times = prm.get_integer("Local pre-refinements");
        m_max_adaptive_refine_times =
          prm.get_integer("Max adaptive refinements per step");
        m_max_allowed_refinement_level =
          prm.get_integer("Max allowed refinement level");
        m_phasefield_refine_threshold = prm.get_double("Phase-field threshold");
        m_allowed_max_h_l_ratio       = prm.get_double("Max h/l ratio");
      }
      prm.leave_subsection();
    }

    void
    StaggeredScheme::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Staggered scheme");
      {
        prm.declare_entry("Max iterations",
                          "1000",
                          Patterns::Integer(0),
                          "Maximum allowed number of staggered iterations per "
                          "time step");

        prm.declare_entry(
          "Convergence criterion",
          "Residual",
          Patterns::Selection(selection_pattern<ConvergenceCriterion>()),
          "Convergence test of the staggered loop: Residual (residuals and "
          "increments of u and d below their tolerances), Energy (angle of "
          "the energy decrease, atan((E_prev - E) / (E_1 - E) * (k - 1)), "
          "between 0 and 1 degree; E_1 = energy after the first iteration) "
          "or SinglePass (one staggered iteration per step, no test)");

        prm.declare_entry("Tolerance u residual",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Mechanical residual tolerance");

        prm.declare_entry("Tolerance d residual",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Phasefield residual tolerance");

        prm.declare_entry("Tolerance u increment",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Mechanical increment tolerance");

        prm.declare_entry("Tolerance d increment",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Phasefield increment tolerance");

        prm.declare_entry(
          "Over-relaxation omega",
          "1.0",
          Patterns::Double(),
          "Over-relaxation omega for the accelerated staggered scheme");

        prm.declare_entry(
          "Anderson acceleration depth",
          "0",
          Patterns::Integer(0),
          "The most recent m steps (depth) used for the Anderson "
          "acceleration. Zero"
          " means no acceleration.");

        prm.declare_entry(
          "Residual reductions before Anderson",
          "5",
          Patterns::Integer(0),
          "Switch from over-relaxation back to Anderson acceleration (restart) "
          "after this number of consecutive residual reductions");

        prm.declare_entry(
          "Suspend acceleration after capped sub-solve",
          "true",
          Patterns::Bool(),
          "If the u- or d-Newton loop hits its max iterations in a staggered "
          "iteration (after the first), switch off over-relaxation and "
          "Anderson acceleration for the rest of the time step; they are "
          "switched on again in the next time step. A capped d-solve inside "
          "the over-relaxation also rejects the relaxed state. Default true; "
          "older versions behaved as false");

        prm.declare_entry(
          "Reject reversing Anderson step",
          "true",
          Patterns::Bool(),
          "Also reject an Anderson step that points against the plain "
          "staggered increment of the same iteration (u and d). With a "
          "contraction factor above 1 (iterates drifting slowly away from an "
          "unstable state, e.g. the homogeneous 1D bar at the onset of "
          "localization), the Anderson extrapolation goes back towards that "
          "state, which the residual test cannot see. Default true; older "
          "versions behaved as false");
      }
      prm.leave_subsection();
    }

    void
    StaggeredScheme::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Staggered scheme");
      {
        m_max_staggered_iteration = prm.get_integer("Max iterations");
        m_convergence_criterion   = parse_selection<ConvergenceCriterion>(
          prm.get("Convergence criterion"));

        m_tol_u_residual = prm.get_double("Tolerance u residual");
        m_tol_d_residual = prm.get_double("Tolerance d residual");

        m_tol_u_incr = prm.get_double("Tolerance u increment");
        m_tol_d_incr = prm.get_double("Tolerance d increment");

        m_over_relaxation_omega = prm.get_double("Over-relaxation omega");
        m_anderson_depth = prm.get_integer("Anderson acceleration depth");
        m_omega_aa_switch =
          prm.get_integer("Residual reductions before Anderson");
        m_suspend_acceleration_on_capped_subsolve =
          prm.get_bool("Suspend acceleration after capped sub-solve");
        m_reject_reversing_anderson_step =
          prm.get_bool("Reject reversing Anderson step");
      }
      prm.leave_subsection();
    }

    void
    DisplacementSubproblem::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Displacement subproblem");
      {
        prm.declare_entry("Max Newton iterations",
                          "20",
                          Patterns::Integer(0),
                          "Number of Newton iterations allowed for the "
                          "displacement subproblem (accepted unconverged "
                          "when reached)");

        prm.declare_entry("Newton tolerance",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Newton tolerance for the displacement subproblem");

        prm.declare_entry(
          "Line search",
          "true",
          Patterns::Bool(),
          "Backtracking line search (Armijo on the energy, d and C fixed) in "
          "the Newton loop of the displacement subproblem. Default true; "
          "older versions behaved as false");
      }
      prm.leave_subsection();
    }

    void
    DisplacementSubproblem::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Displacement subproblem");
      {
        m_max_iterations_u = prm.get_integer("Max Newton iterations");
        m_tol_u_newton     = prm.get_double("Newton tolerance");
        m_line_search_u    = prm.get_bool("Line search");
      }
      prm.leave_subsection();
    }

    void
    PhasefieldSubproblem::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Phase-field subproblem");
      {
        prm.declare_entry("Max Newton iterations",
                          "20",
                          Patterns::Integer(0),
                          "Number of Newton iterations allowed for the "
                          "phase-field subproblem (accepted unconverged "
                          "when reached)");

        prm.declare_entry("Newton tolerance",
                          "1.0e-9",
                          Patterns::Double(0.0),
                          "Newton tolerance for the phase-field subproblem");

        prm.declare_entry(
          "Lower bound",
          "zero",
          Patterns::Selection(selection_pattern<PhasefieldLowerBound>()),
          "Lower bound enforced on the phase field (active-set Newton): none "
          "(unbounded), zero (d >= 0, default), or previous step (d >= d_n, "
          "enforces irreversibility; the crack driving force is then the "
          "current positive strain energy instead of its history maximum). "
          "With zero or previous step, d after over-relaxation or Anderson "
          "acceleration is also limited at 1 (unless the upper bound is "
          "enforced). Older versions used none");

        prm.declare_entry(
          "Upper bound",
          "one",
          Patterns::Selection(selection_pattern<PhasefieldUpperBound>()),
          "Upper bound enforced on the phase field (active-set Newton, "
          "together with any lower bound): none, or one (default; d <= 1; d "
          "after over-relaxation or Anderson acceleration is projected onto "
          "the bounds). Requires a residual stiffness > 0 in "
          "every material region, since g(1) = 0 makes the u-tangent "
          "singular. Older versions used none");

        prm.declare_entry(
          "Tangent",
          "convexified",
          Patterns::Selection(selection_pattern<PhasefieldTangent>()),
          "Tangent of the phase-field Newton: exact, or convexified (modified "
          "Newton: at each quadrature point the coefficient of N_i N_j, "
          "gc/(c_alpha l) alpha''(d) + eta/dt + g''(d) H, is clamped at 0; "
          "the gradient term and the residual are unchanged). The exact "
          "tangent can be indefinite where the driving force is small (e.g. "
          "lower bound previous step), which forces the LU fallback; the "
          "convexified one (default) stays positive definite (Cholesky). "
          "Older versions used exact");

        prm.declare_entry(
          "Line search",
          "false",
          Patterns::Bool(),
          "Backtracking line search (Armijo on the phase-field energy with "
          "the crack driving force fixed) along the projected Newton path "
          "d(a) = P(d + a du) in the Newton loop of the phase-field "
          "subproblem; every trial stays within the bounds. Skipped (full "
          "step) where du is no descent direction, e.g. with an indefinite "
          "exact tangent");
      }
      prm.leave_subsection();
    }

    void
    PhasefieldSubproblem::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Phase-field subproblem");
      {
        m_max_iterations_d = prm.get_integer("Max Newton iterations");
        m_tol_d_newton     = prm.get_double("Newton tolerance");
        m_phasefield_lower_bound =
          parse_selection<PhasefieldLowerBound>(prm.get("Lower bound"));
        m_phasefield_upper_bound =
          parse_selection<PhasefieldUpperBound>(prm.get("Upper bound"));
        m_phasefield_tangent =
          parse_selection<PhasefieldTangent>(prm.get("Tangent"));
        m_line_search_d = prm.get_bool("Line search");
      }
      prm.leave_subsection();
    }

    void
    LinearSolver::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Linear solver");
      {
        prm.declare_entry("Type",
                          "Direct",
                          Patterns::Selection(
                            selection_pattern<LinearSolverType>()),
                          "Solver for the linear systems of the u and d "
                          "subproblems: Direct (Cholesky with LU fallback) or "
                          "CG");

        prm.declare_entry("Preconditioner",
                          "SSOR",
                          Patterns::Selection(
                            selection_pattern<CGPreconditioner>()),
                          "Preconditioner of CG (used only with Type = CG): "
                          "SSOR or Jacobi");

        prm.declare_entry("SSOR relaxation parameter",
                          "1.2",
                          Patterns::Double(0.0, 2.0),
                          "Relaxation parameter omega of SSOR, 0 < omega < 2 "
                          "(used only with Preconditioner = SSOR)");
      }
      prm.leave_subsection();
    }

    void
    LinearSolver::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Linear solver");
      {
        m_type_linear_solver =
          parse_selection<LinearSolverType>(prm.get("Type"));
        m_cg_preconditioner =
          parse_selection<CGPreconditioner>(prm.get("Preconditioner"));
        m_ssor_relaxation = prm.get_double("SSOR relaxation parameter");
        // SSOR is positive definite only for 0 < omega < 2 (the pattern
        // includes the end points)
        AssertThrow(m_ssor_relaxation > 0.0 && m_ssor_relaxation < 2.0,
                    ExcMessage("Linear solver: 'SSOR relaxation parameter' "
                               "must lie in (0, 2)."));
      }
      prm.leave_subsection();
    }

    void
    Output::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Output");
      {
        prm.declare_entry("Log file name",
                          "Output.log",
                          Patterns::FileName(Patterns::FileName::input),
                          "Name of the file for log");

        prm.declare_entry("Iteration history",
                          "yes",
                          Patterns::Selection("yes|no"),
                          "Write the staggered iteration history to the log "
                          "file?");

        prm.declare_entry("VTU output interval",
                          "1",
                          Patterns::Integer(1),
                          "Write a .vtu file every this many time steps; the "
                          "initial state and the last step are always "
                          "written. All written files are listed with their "
                          "time in Solution-<dim>d.pvd.");

        prm.declare_entry("VTU output directory",
                          "vtu",
                          Patterns::Anything(),
                          "Directory (relative to the run directory) for the "
                          ".vtu files, Solution-<dim>d.pvd and "
                          "original_mesh.vtu; created if it does not exist. "
                          "Empty: the run directory.");
      }
      prm.leave_subsection();
    }

    void
    Output::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Output");
      {
        m_logfile_name             = prm.get("Log file name");
        m_output_iteration_history = prm.get_bool("Iteration history");
        m_vtu_output_interval      = prm.get_integer("VTU output interval");
        m_vtu_output_directory     = prm.get("VTU output directory");
      }
      prm.leave_subsection();
    }

    void
    Checkpoint::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Checkpoint");
      {
        prm.declare_entry(
          "Checkpoint interval",
          "0",
          Patterns::Integer(0),
          "Write checkpoint-<step>.bin (in Checkpoint directory) every this many time "
          "steps and after the last step; 0: no checkpoints. Only with Mesh "
          "refinement/Strategy = pre-refine.");

        prm.declare_entry(
          "Checkpoints kept",
          "2",
          Patterns::Integer(0),
          "Number of the most recent checkpoint files of this run that are "
          "kept; older ones written by this run are deleted. 0: keep all.");

        prm.declare_entry("Checkpoint directory",
                          "restart",
                          Patterns::Anything(),
                          "Directory for the checkpoint files, created if "
                          "needed; empty: current directory.");

        prm.declare_entry(
          "Restart from",
          "",
          Patterns::Anything(),
          "Checkpoint file to continue from (path relative to the run "
          "directory, e.g. restart/checkpoint-100.bin); empty: start at "
          "t = 0. Mesh, "
          "finite elements, quadrature, model and materials must be those of "
          "the run that wrote it (the mesh size, the number of quadrature "
          "points and of DoFs are checked); time intervals after the "
          "checkpoint, tolerances, acceleration, solver and output settings "
          "may differ. The log file is appended to.");
      }
      prm.leave_subsection();
    }

    void
    Checkpoint::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Checkpoint");
      {
        m_checkpoint_interval  = prm.get_integer("Checkpoint interval");
        m_checkpoints_kept     = prm.get_integer("Checkpoints kept");
        m_checkpoint_directory = prm.get("Checkpoint directory");
        m_restart_file         = prm.get("Restart from");
      }
      prm.leave_subsection();
    }

    void
    Materials::declare_parameters(ParameterHandler                &prm,
                                  const std::vector<unsigned int> &region_ids)
    {
      for (const unsigned int id : region_ids)
        {
          prm.enter_subsection("Material region " + std::to_string(id));
          {
            // no default: these have to be given for every region
            const bool required = true;
            prm.declare_entry("Lame lambda",
                              "0.0",
                              Patterns::Double(),
                              "Lame constant lambda",
                              required);
            prm.declare_entry("Lame mu",
                              "0.0",
                              Patterns::Double(0.0),
                              "Shear modulus mu",
                              required);
            prm.declare_entry("Length scale",
                              "0.0",
                              Patterns::Double(0.0),
                              "Phase-field length scale l",
                              required);
            prm.declare_entry("Critical energy release rate",
                              "0.0",
                              Patterns::Double(0.0),
                              "Critical energy release rate gc",
                              required);
            prm.declare_entry("Tensile strength",
                              "0.0",
                              Patterns::Double(0.0),
                              "Tensile strength ft (not used by AT2)",
                              required);
            prm.declare_entry("Degradation exponent p",
                              "0.0",
                              Patterns::Double(0.0),
                              "p in (1-d)^p of the rational degradation "
                              "function (PFCZM: p = 1 or p >= 2; "
                              "AT1-Cohesive: p = 1 or 2)",
                              required);
            prm.declare_entry("Degradation coefficient a2",
                              "0.0",
                              Patterns::Double(),
                              "a2 of the a1*a2*d^2 term in the denominator of "
                              "the rational degradation function (PFCZM "
                              "linear softening -0.5, exponential 2^(5/3)-3)",
                              required);
            prm.declare_entry("Degradation coefficient a3",
                              "0.0",
                              Patterns::Double(),
                              "a3 of the a1*a3*d^3 term in the denominator of "
                              "the rational degradation function",
                              required);

            // optional, with defaults
            prm.declare_entry("Viscosity",
                              "0.0",
                              Patterns::Double(0.0),
                              "Viscosity eta of the phase-field regularization "
                              "(default 0)");
            prm.declare_entry(
              "Residual stiffness",
              "1.0e-9",
              Patterns::Double(0.0),
              "Residual stiffness k of the mechanics: the "
              "positive part of the stress, tangent and "
              "strain energy is degraded by (1 - k) g(d) + k "
              "instead of g(d), and the crack driving force in "
              "the d-equation by (1 - k). Must be > 0 with "
              "\"Upper bound = one\" (Phase-field subproblem). Typical "
              "1e-9 to 1e-6 (default 1e-9); older versions "
              "used 0");
          }
          prm.leave_subsection();
        }
    }

    void
    Materials::parse_parameters(ParameterHandler                &prm,
                                const std::vector<unsigned int> &region_ids)
    {
      m_material_parameters.clear();
      for (const unsigned int id : region_ids)
        {
          prm.enter_subsection("Material region " + std::to_string(id));
          {
            MaterialParameters mp;
            mp.lame_lambda  = prm.get_double("Lame lambda");
            mp.lame_mu      = prm.get_double("Lame mu");
            mp.length_scale = prm.get_double("Length scale");
            mp.gc           = prm.get_double("Critical energy release rate");
            mp.viscosity    = prm.get_double("Viscosity");
            mp.residual_k   = prm.get_double("Residual stiffness");
            mp.tensile_strength = prm.get_double("Tensile strength");
            mp.p                = prm.get_double("Degradation exponent p");
            mp.a2               = prm.get_double("Degradation coefficient a2");
            mp.a3               = prm.get_double("Degradation coefficient a3");
            m_material_parameters[id] = mp;
          }
          prm.leave_subsection();
        }
    }

    AllParameters::AllParameters(const std::string &input_file)
    {
      ParameterHandler prm;
      declare_parameters(prm);

      // The material subsections depend on the region ids, so read the file
      // twice: first only for the ids (the not yet declared material
      // subsections are skipped), then with the material subsections
      // declared, rejecting unknown entries and missing required ones.
      prm.parse_input(input_file, "", /*skip_undefined=*/true);
      prm.enter_subsection("Model");
      const std::vector<unsigned int> region_ids =
        parse_material_region_ids(prm);
      prm.leave_subsection();

      Materials::declare_parameters(prm, region_ids);
      prm.parse_input(input_file,
                      "",
                      /*skip_undefined=*/false,
                      /*assert_mandatory_entries_are_found=*/true);
      parse_parameters(prm);
      Materials::parse_parameters(prm, m_material_region_ids);
      for (auto &[id, mp] : m_material_parameters)
        {
          AssertThrow(m_phasefield_model == PhasefieldModel::AT2 ||
                        mp.tensile_strength > 0.0,
                      ExcMessage("Tensile strength must be > 0 for the "
                                 "phase-field models other than AT2 "
                                 "(material region " +
                                 std::to_string(id) + ")."));
          mp.set_derived_quantities(m_phasefield_model);
        }

      AssertThrow((m_checkpoint_interval == 0 && m_restart_file.empty()) ||
                    m_refinement_strategy == RefinementStrategy::pre_refine,
                  ExcMessage("Checkpoint/restart (subsection Checkpoint) is "
                             "only implemented for Mesh refinement/Strategy = "
                             "pre-refine (the mesh is rebuilt from the "
                             "parameter file, not stored)."));

      m_parameter_file = input_file;
      std::ostringstream echo;
      prm.print_parameters(echo,
                           ParameterHandler::ShortPRM |
                             ParameterHandler::KeepDeclarationOrder);
      m_parameter_echo = echo.str();

      for (const auto &[id, mp] : m_material_parameters)
        AssertThrow(m_phasefield_upper_bound == PhasefieldUpperBound::none ||
                      mp.residual_k > 0.0,
                    ExcMessage("Upper bound = one (subsection Phase-field "
                               "subproblem) requires Residual stiffness > "
                               "0 (material region " +
                               std::to_string(id) +
                               "): with d = 1, g(d) = 0 and the u-tangent is "
                               "singular."));
    }

    void
    AllParameters::declare_parameters(ParameterHandler &prm)
    {
      Problem::declare_parameters(prm);
      Model::declare_parameters(prm);
      TimeInfo::declare_parameters(prm);
      FESystem::declare_parameters(prm);
      MeshRefinement::declare_parameters(prm);
      StaggeredScheme::declare_parameters(prm);
      DisplacementSubproblem::declare_parameters(prm);
      PhasefieldSubproblem::declare_parameters(prm);
      LinearSolver::declare_parameters(prm);
      Output::declare_parameters(prm);
      Checkpoint::declare_parameters(prm);
    }

    void
    AllParameters::parse_parameters(ParameterHandler &prm)
    {
      Problem::parse_parameters(prm);
      Model::parse_parameters(prm);
      TimeInfo::parse_parameters(prm);
      FESystem::parse_parameters(prm);
      MeshRefinement::parse_parameters(prm);
      StaggeredScheme::parse_parameters(prm);
      DisplacementSubproblem::parse_parameters(prm);
      PhasefieldSubproblem::parse_parameters(prm);
      LinearSolver::parse_parameters(prm);
      Output::parse_parameters(prm);
      Checkpoint::parse_parameters(prm);
    }
  } // namespace Parameters
} // namespace PhaseField
