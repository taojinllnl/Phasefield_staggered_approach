/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Material model: linear isotropic elasticity with the additive
// (spectral) strain-energy split and phase-field degradation, evaluated per
// quadrature point

#ifndef PHASEFIELD_MATERIALMODEL_H
#define PHASEFIELD_MATERIALMODEL_H

#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>

#include <deal.II/physics/elasticity/standard_tensors.h>

#include <cmath>
#include <memory>

#include "ConstitutiveFunctions.h"
#include "Parameters.h"
#include "Selections.h"
#include "SpectrumDecomposition.h"

namespace PhaseField
{
  using namespace dealii;

  // Model choices of the prm file that the material update needs; the same
  // for all material regions (one instance, owned by the solver)
  struct MaterialModelSettings
  {
    PhasefieldModel  phasefield_model;
    bool             plane_stress;
    PlaneStressSplit plane_stress_split;
  };

  template <int dim>
  class LinearIsotropicElasticityAdditiveSplit
  {
  public:
    explicit LinearIsotropicElasticityAdditiveSplit(
      std::shared_ptr<const MaterialParameters> material_parameters)
      : m_material_parameters(std::move(material_parameters))
      , m_phase_field_value(0.0)
      , m_grad_phasefield(Tensor<1, dim>())
      , m_strain(SymmetricTensor<2, dim>())
      , m_stress(SymmetricTensor<2, dim>())
      , m_stress_positive(SymmetricTensor<2, dim>())
      , m_mechanical_C(SymmetricTensor<4, dim>())
      , m_stress_zz(0.0)
      , m_strain_energy_positive(0.0)
      , m_strain_energy_negative(0.0)
      , m_strain_energy_total(0.0)
      , m_crack_energy_dissipation(0.0)
    {
      Assert(m_material_parameters != nullptr, ExcInternalError());
    }

    const MaterialParameters &
    get_material_parameters() const
    {
      return *m_material_parameters;
    }

    const SymmetricTensor<4, dim> &
    get_mechanical_C() const
    {
      return m_mechanical_C;
    }

    const SymmetricTensor<2, dim> &
    get_cauchy_stress() const
    {
      return m_stress;
    }

    // out-of-plane stress in 2D (plane strain; 0 for plane stress and 3D)
    double
    get_stress_zz() const
    {
      return m_stress_zz;
    }

    const SymmetricTensor<2, dim> &
    get_strain() const
    {
      return m_strain;
    }

    const SymmetricTensor<2, dim> &
    get_cauchy_stress_positive() const
    {
      return m_stress_positive;
    }

    double
    get_positive_strain_energy() const
    {
      return m_strain_energy_positive;
    }

    double
    get_negative_strain_energy() const
    {
      return m_strain_energy_negative;
    }

    double
    get_total_strain_energy() const
    {
      return m_strain_energy_total;
    }

    double
    get_crack_energy_dissipation() const
    {
      return m_crack_energy_dissipation;
    }

    double
    get_phase_field_value() const
    {
      return m_phase_field_value;
    }

    double
    get_lame_lambda() const
    {
      return m_material_parameters->lame_lambda;
    }

    double
    get_lame_mu() const
    {
      return m_material_parameters->lame_mu;
    }

    double
    get_length_scale() const
    {
      return m_material_parameters->length_scale;
    }

    double
    get_viscosity() const
    {
      return m_material_parameters->viscosity;
    }

    const Tensor<1, dim>
    get_phase_field_gradient() const
    {
      return m_grad_phasefield;
    }

    double
    get_critical_energy_release_rate() const
    {
      return m_material_parameters->gc;
    }

    double
    get_tensile_strength() const
    {
      return m_material_parameters->tensile_strength;
    }

    double
    get_p() const
    {
      return m_material_parameters->p;
    }

    double
    get_a1() const
    {
      return m_material_parameters->a1;
    }

    double
    get_a2() const
    {
      return m_material_parameters->a2;
    }

    double
    get_a3() const
    {
      return m_material_parameters->a3;
    }

    double
    get_history_energy_threshold() const
    {
      return m_material_parameters->history_energy_threshold;
    }

    // Computes the stress, tangent and energies from u and d
    void
    update_material_data(const SymmetricTensor<2, dim> &strain,
                         const double                   phase_field_value,
                         const Tensor<1, dim>          &grad_phasefield,
                         const double phase_field_value_previous_step,
                         const double delta_time,
                         const MaterialModelSettings &settings);

  private:
    // constants of the material region (shared, not owned per point)
    std::shared_ptr<const MaterialParameters> m_material_parameters;
    double                                    m_phase_field_value;
    Tensor<1, dim>                            m_grad_phasefield;
    SymmetricTensor<2, dim>                   m_strain;
    SymmetricTensor<2, dim>                   m_stress;
    SymmetricTensor<2, dim>                   m_stress_positive;
    SymmetricTensor<4, dim>                   m_mechanical_C;
    double                                    m_stress_zz;
    double                                    m_strain_energy_positive;
    double                                    m_strain_energy_negative;
    double                                    m_strain_energy_total;
    double                                    m_crack_energy_dissipation;
  };

  template <int dim>
  void
  LinearIsotropicElasticityAdditiveSplit<dim>::update_material_data(
    const SymmetricTensor<2, dim> &strain,
    const double                   phase_field_value,
    const Tensor<1, dim>          &grad_phasefield,
    const double                   phase_field_value_previous_step,
    const double                   delta_time,
    const MaterialModelSettings   &settings)
  {
    const MaterialParameters &mp = *m_material_parameters;

    // Total strain grad^{(s)}u
    m_strain            = strain;
    m_phase_field_value = phase_field_value;
    m_grad_phasefield   = grad_phasefield;

    const double phase_field_coeff_constant =
      phasefield_coefficient_constant(settings.phasefield_model);

    Vector<double>              eigenvalues(dim);
    std::vector<Tensor<1, dim>> eigenvectors(dim);
    usr_spectrum_decomposition::spectrum_decomposition<dim>(strain,
                                                            eigenvalues,
                                                            eigenvectors);

    SymmetricTensor<2, dim> strain_positive, strain_negative;
    strain_positive =
      usr_spectrum_decomposition::positive_tensor(eigenvalues, eigenvectors);
    strain_negative =
      usr_spectrum_decomposition::negative_tensor(eigenvalues, eigenvectors);

    SymmetricTensor<4, dim> projector_positive, projector_negative;
    usr_spectrum_decomposition::positive_negative_projectors(
      eigenvalues, eigenvectors, projector_positive, projector_negative);

    SymmetricTensor<2, dim> stress_positive, stress_negative;
    const double degradation = degradation_function(m_phase_field_value,
                                                    mp.p,
                                                    mp.a1,
                                                    mp.a2,
                                                    mp.a3,
                                                    settings.phasefield_model);
    // degradation of the mechanics with residual stiffness k (k = 0 gives
    // g(d) exactly)
    const double mechanical_degradation =
      (1.0 - mp.residual_k) * degradation + mp.residual_k;
    // 2D plane strain and 3D cases
    double my_lambda = mp.lame_lambda;

    // 2D plane stress with the 3D split: e_z is an eigenvector of the 3D
    // strain (eps_xz = eps_yz = 0), so its eigenvalues are the in-plane ones
    // and eps_zz, and eps_zz follows from sigma_zz = 0 (closed form, see
    // plane_stress_eps_zz). Zero in all other cases.
    const bool plane_stress_3d_split =
      dim == 2 && settings.plane_stress &&
      settings.plane_stress_split == PlaneStressSplit::three_d;
    const double eps_zz = plane_stress_3d_split ?
                            plane_stress_eps_zz(trace(strain),
                                                mechanical_degradation,
                                                mp.lame_lambda,
                                                mp.lame_mu) :
                            0.0;

    // 2D plane stress case with the in-plane split
    if (dim == 2 && settings.plane_stress && !plane_stress_3d_split)
      my_lambda =
        2 * mp.lame_mu * mp.lame_lambda / (mp.lame_lambda + 2 * mp.lame_mu);

    // trace of the strain (3D trace with eps_zz for the 3D plane-stress
    // split)
    const double I_1 = trace(strain) + eps_zz;

    stress_positive =
      my_lambda * usr_spectrum_decomposition::positive_ramp_function(I_1) *
        Physics::Elasticity::StandardTensors<dim>::I +
      2 * mp.lame_mu * strain_positive;
    stress_negative =
      my_lambda * usr_spectrum_decomposition::negative_ramp_function(I_1) *
        Physics::Elasticity::StandardTensors<dim>::I +
      2 * mp.lame_mu * strain_negative;

    m_stress = mechanical_degradation * stress_positive + stress_negative;

    // Out-of-plane stress. Plane strain (eps_zz = 0): e_z is an eigenvector
    // with eigenvalue 0, so 2 mu eps_zz^+- = 0 and only the volumetric part is
    // left, sigma_zz = g_k lambda <tr eps>_+ + lambda <tr eps>_-. Plane
    // stress: sigma_zz = 0. 3D: not used.
    if (dim == 2 && !settings.plane_stress)
      m_stress_zz =
        mechanical_degradation * my_lambda *
          usr_spectrum_decomposition::positive_ramp_function(I_1) +
        my_lambda * usr_spectrum_decomposition::negative_ramp_function(I_1);
    else
      m_stress_zz = 0.0;

    m_stress_positive = stress_positive;

    SymmetricTensor<4, dim> C_positive, C_negative;
    C_positive = my_lambda *
                   usr_spectrum_decomposition::heaviside_function(I_1) *
                   Physics::Elasticity::StandardTensors<dim>::IxI +
                 2 * mp.lame_mu * projector_positive;
    C_negative = my_lambda *
                   usr_spectrum_decomposition::heaviside_function(-I_1) *
                   Physics::Elasticity::StandardTensors<dim>::IxI +
                 2 * mp.lame_mu * projector_negative;
    m_mechanical_C = mechanical_degradation * C_positive + C_negative;

    // 3D plane-stress split: static condensation of eps_zz. d sigma_zz = 0
    // gives d eps_zz = -C_33cd d eps_cd / C_3333, so the in-plane tangent is
    // C_abcd - C_ab33 C_33cd / C_3333. e_z is an eigenvector, so the coupling
    // is purely volumetric, C_ab33 = C_33ab = lambda_tr delta_ab with
    // lambda_tr = lambda (g_k H(tr eps) + H(-tr eps)), and
    // C_3333 = lambda_tr + 2 mu (g_k H(eps_zz) + H(-eps_zz)).
    if (plane_stress_3d_split)
      {
        const double lambda_tr =
          my_lambda * (mechanical_degradation *
                         usr_spectrum_decomposition::heaviside_function(I_1) +
                       usr_spectrum_decomposition::heaviside_function(-I_1));
        const double C_zzzz =
          lambda_tr +
          2 * mp.lame_mu *
            (mechanical_degradation *
               usr_spectrum_decomposition::heaviside_function(eps_zz) +
             usr_spectrum_decomposition::heaviside_function(-eps_zz));
        if (C_zzzz > 0.0)
          m_mechanical_C -= lambda_tr * lambda_tr / C_zzzz *
                            Physics::Elasticity::StandardTensors<dim>::IxI;
      }

    m_strain_energy_positive =
      0.5 * my_lambda *
        usr_spectrum_decomposition::positive_ramp_function(I_1) *
        usr_spectrum_decomposition::positive_ramp_function(I_1) +
      mp.lame_mu * strain_positive * strain_positive +
      mp.lame_mu * usr_spectrum_decomposition::positive_ramp_function(eps_zz) *
        usr_spectrum_decomposition::positive_ramp_function(eps_zz);

    m_strain_energy_negative =
      0.5 * my_lambda *
        usr_spectrum_decomposition::negative_ramp_function(I_1) *
        usr_spectrum_decomposition::negative_ramp_function(I_1) +
      mp.lame_mu * strain_negative * strain_negative +
      mp.lame_mu * usr_spectrum_decomposition::negative_ramp_function(eps_zz) *
        usr_spectrum_decomposition::negative_ramp_function(eps_zz);

    m_strain_energy_total = mechanical_degradation * m_strain_energy_positive +
                            m_strain_energy_negative;

    const double phase_field_geo_value =
      phasefield_geometry_function(m_phase_field_value,
                                   settings.phasefield_model);

    m_crack_energy_dissipation =
      mp.gc * (1.0 / phase_field_coeff_constant / mp.length_scale *
                 phase_field_geo_value +
               mp.length_scale / phase_field_coeff_constant *
                 m_grad_phasefield * m_grad_phasefield)
      // the term due to viscosity regularization
      + (m_phase_field_value - phase_field_value_previous_step) *
          (m_phase_field_value - phase_field_value_previous_step) * 0.5 *
          mp.viscosity / delta_time;
  }
} // namespace PhaseField

#endif // PHASEFIELD_MATERIALMODEL_H
