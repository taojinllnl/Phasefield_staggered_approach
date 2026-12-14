/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Quadrature point data: the material state of one quadrature point

#ifndef PHASEFIELD_POINTHISTORY_H
#define PHASEFIELD_POINTHISTORY_H

#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>

#include <memory>

#include "MaterialModel.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  class PointHistory
  {
  public:
    PointHistory()
      : m_history_max_positive_strain_energy(0.0)
    {}

    virtual ~PointHistory() = default;

    void
    setup_lqp(
      const std::shared_ptr<const MaterialParameters> &material_parameters,
      const MaterialModelSettings                     &settings)
    {
      m_material =
        std::make_shared<LinearIsotropicElasticityAdditiveSplit<dim>>(
          material_parameters);

      // m_history_max_positive_strain_energy is only the maximum positive
      // strain energy; the energy threshold of the non-AT2 models
      // (get_history_energy_threshold()) is applied where it is used
      m_history_max_positive_strain_energy = 0.0;

      update_field_values(
        SymmetricTensor<2, dim>(), 0.0, Tensor<1, dim>(), 0.0, 1.0, settings);
    }

    void
    update_field_values(const SymmetricTensor<2, dim> &strain,
                        const double                   phase_field_value,
                        const Tensor<1, dim>          &grad_phasefield,
                        const double phase_field_value_previous_step,
                        const double delta_time,
                        const MaterialModelSettings &settings)
    {
      m_material->update_material_data(strain,
                                       phase_field_value,
                                       grad_phasefield,
                                       phase_field_value_previous_step,
                                       delta_time,
                                       settings);
    }

    void
    update_history_variable()
    {
      double current_positive_strain_energy =
        m_material->get_positive_strain_energy();
      m_history_max_positive_strain_energy =
        std::fmax(m_history_max_positive_strain_energy,
                  current_positive_strain_energy);
    }

    // This is the function used to assign the history variable after remeshing
    void
    assign_history_variable(double history_variable_value)
    {
      m_history_max_positive_strain_energy = history_variable_value;
    }

    double
    get_current_positive_strain_energy() const
    {
      return m_material->get_positive_strain_energy();
    }

    const SymmetricTensor<4, dim> &
    get_mechanical_C() const
    {
      return m_material->get_mechanical_C();
    }

    const SymmetricTensor<2, dim> &
    get_cauchy_stress() const
    {
      return m_material->get_cauchy_stress();
    }

    double
    get_stress_zz() const
    {
      return m_material->get_stress_zz();
    }

    const SymmetricTensor<2, dim> &
    get_strain() const
    {
      return m_material->get_strain();
    }

    const SymmetricTensor<2, dim> &
    get_cauchy_stress_positive() const
    {
      return m_material->get_cauchy_stress_positive();
    }

    double
    get_total_strain_energy() const
    {
      return m_material->get_total_strain_energy();
    }

    double
    get_crack_energy_dissipation() const
    {
      return m_material->get_crack_energy_dissipation();
    }

    double
    get_phase_field_value() const
    {
      return m_material->get_phase_field_value();
    }

    const Tensor<1, dim>
    get_phase_field_gradient() const
    {
      return m_material->get_phase_field_gradient();
    }

    double
    get_critical_energy_release_rate() const
    {
      return m_material->get_critical_energy_release_rate();
    }

    double
    get_history_max_positive_strain_energy() const
    {
      return m_history_max_positive_strain_energy;
    }

    double
    get_length_scale() const
    {
      return m_material->get_length_scale();
    }

    double
    get_viscosity() const
    {
      return m_material->get_viscosity();
    }

    double
    get_p() const
    {
      return m_material->get_p();
    }

    double
    get_a1() const
    {
      return m_material->get_a1();
    }

    double
    get_a2() const
    {
      return m_material->get_a2();
    }

    double
    get_a3() const
    {
      return m_material->get_a3();
    }

    double
    get_residual_k() const
    {
      return m_material->get_material_parameters().residual_k;
    }

    double
    get_lame_lambda() const
    {
      return m_material->get_lame_lambda();
    }

    double
    get_lame_mu() const
    {
      return m_material->get_lame_mu();
    }

    double
    get_tensile_strength() const
    {
      return m_material->get_tensile_strength();
    }

    double
    get_history_energy_threshold() const
    {
      return m_material->get_history_energy_threshold();
    }

  private:
    std::shared_ptr<LinearIsotropicElasticityAdditiveSplit<dim>> m_material;
    double m_history_max_positive_strain_energy;
  };
} // namespace PhaseField

#endif // PHASEFIELD_POINTHISTORY_H
