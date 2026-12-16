/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Input parameters: the material constants of one region and one struct per
// prm subsection, collected in AllParameters

#ifndef PHASEFIELD_PARAMETERS_H
#define PHASEFIELD_PARAMETERS_H

#include <deal.II/base/parameter_handler.h>

#include <array>
#include <map>
#include <string>
#include <vector>

#include "Selections.h"

namespace PhaseField
{
  using namespace dealii;

  // Material constants of one material region (subsection "Material region
  // <id>" of the parameter file), shared by all quadrature points of that
  // region
  struct MaterialParameters
  {
    double lame_lambda;
    double lame_mu;
    double length_scale;
    double gc;
    // viscosity eta of the phase-field regularization
    double viscosity;
    // residual stiffness of the mechanics: (1 - k) g(d) + k
    double residual_k;
    double tensile_strength;
    // parameters of the rational degradation function
    double p;
    double a2;
    double a3;

    // derived from the data above and the phase-field model (set by
    // set_derived_quantities()):
    // a1 of the rational degradation function (PFCZM, AT1-Cohesive; else 0)
    double a1;
    // strain energy threshold of the crack driving force (AT1: 3 gc / (16
    // l), PFCZM and AT1-Cohesive: ft^2 / (2 E0), AT2: 0)
    double history_energy_threshold;

    // E0 = Young's modulus of the 3D material, used for the 1D strain energy
    // at fracture ft^2 / (2 E0)
    double
    youngs_modulus_3d() const
    {
      return lame_mu * (3 * lame_lambda + 2 * lame_mu) /
             (lame_lambda + lame_mu);
    }

    void
    set_derived_quantities(const PhasefieldModel phasefield_model);
  };

  namespace Parameters
  {
    // what is simulated: geometry, boundary conditions and loading (scenario),
    // body force and surface traction
    struct Problem
    {
      unsigned int     m_dimension;
      unsigned int     m_scenario;
      bool             m_plane_stress;
      PlaneStressSplit m_plane_stress_split;
      int              m_reaction_force_face_id;
      // body force (N/m^3)
      double m_x_component;
      double m_y_component;
      double m_z_component;
      // surface normal traction t = value * n (outward normal, positive =
      // tension), dead load on the reference configuration; negative id = none
      int      m_surface_traction_id;
      double   m_surface_normal_traction;
      LoadRamp m_surface_traction_ramp;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    // global model choices, the same for all material regions
    struct Model
    {
      PhasefieldModel           m_phasefield_model;
      std::vector<unsigned int> m_material_region_ids;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct TimeInfo
    {
      // end of the last time interval
      double m_end_time;
      // one row per time interval: start, end, time step size, load rate
      std::vector<std::array<double, 4>> m_time_table;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct FESystem
    {
      unsigned int m_poly_degree;
      unsigned int m_quad_order;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct MeshRefinement
    {
      RefinementStrategy m_refinement_strategy;
      unsigned int       m_global_refine_times;
      unsigned int       m_local_prerefine_times;
      unsigned int       m_max_adaptive_refine_times;
      int                m_max_allowed_refinement_level;
      double             m_phasefield_refine_threshold;
      double             m_allowed_max_h_l_ratio;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    // outer (staggered u-d) loop: convergence and acceleration
    struct StaggeredScheme
    {
      unsigned int         m_max_staggered_iteration;
      ConvergenceCriterion m_convergence_criterion;

      double m_tol_u_residual;
      double m_tol_d_residual;

      double m_tol_u_incr;
      double m_tol_d_incr;

      double       m_over_relaxation_omega;
      unsigned int m_anderson_depth;
      unsigned int m_omega_aa_switch;
      bool         m_suspend_acceleration_on_capped_subsolve;
      bool         m_reject_reversing_anderson_step;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    // Newton loop of the displacement subproblem
    struct DisplacementSubproblem
    {
      unsigned int m_max_iterations_u;
      double       m_tol_u_newton;
      bool         m_line_search_u;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    // Newton loop of the phase-field subproblem
    struct PhasefieldSubproblem
    {
      unsigned int         m_max_iterations_d;
      double               m_tol_d_newton;
      PhasefieldLowerBound m_phasefield_lower_bound;
      PhasefieldUpperBound m_phasefield_upper_bound;
      PhasefieldTangent    m_phasefield_tangent;
      bool                 m_line_search_d;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct LinearSolver
    {
      LinearSolverType m_type_linear_solver;
      // used only with CG; the relaxation parameter only with SSOR
      CGPreconditioner m_cg_preconditioner;
      double           m_ssor_relaxation;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct Output
    {
      std::string  m_logfile_name;
      bool         m_output_iteration_history;
      unsigned int m_vtu_output_interval;
      std::string  m_vtu_output_directory;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    // checkpoint/restart (pre-refine meshes only: the mesh is rebuilt from
    // the parameter file on restart, not stored)
    struct Checkpoint
    {
      unsigned int m_checkpoint_interval;
      unsigned int m_checkpoints_kept;
      std::string  m_checkpoint_directory;
      std::string  m_restart_file;

      static void
      declare_parameters(ParameterHandler &prm);
      void
      parse_parameters(ParameterHandler &prm);
    };

    struct Materials
    {
      // material data per region id
      std::map<unsigned int, MaterialParameters> m_material_parameters;

      static void
      declare_parameters(ParameterHandler                &prm,
                         const std::vector<unsigned int> &region_ids);
      void
      parse_parameters(ParameterHandler                &prm,
                       const std::vector<unsigned int> &region_ids);
    };

    struct AllParameters : public Problem,
                           public Model,
                           public TimeInfo,
                           public FESystem,
                           public MeshRefinement,
                           public StaggeredScheme,
                           public DisplacementSubproblem,
                           public PhasefieldSubproblem,
                           public LinearSolver,
                           public Output,
                           public Checkpoint,
                           public Materials
    {
      AllParameters(const std::string &input_file);

      // the parameter file and all its entries (defaults included) as
      // printed by ParameterHandler, for the log
      std::string m_parameter_file;
      std::string m_parameter_echo;

      static void
      declare_parameters(ParameterHandler &prm);

      void
      parse_parameters(ParameterHandler &prm);
    };
  } // namespace Parameters
} // namespace PhaseField

#endif // PHASEFIELD_PARAMETERS_H
