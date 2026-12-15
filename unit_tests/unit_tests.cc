/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Unit tests of the pointwise constitutive code against central finite
// differences (run with ctest -R unit, or ./run_unit_tests in the build
// directory; exit code 0 = all passed):
//   A1 positive_negative_projectors: P+- = d eps+- / d eps, P+ + P- = I
//   A2 LinearIsotropicElasticityAdditiveSplit: sigma = d psi / d eps,
//      tangent = d sigma / d eps (3D, plane strain, plane stress with the
//      in-plane and the 3D split)
//   A3 g', g'', alpha', alpha'' of all phase-field models; the root of
//      plane_stress_eps_zz
// Strains near a kink of the split (an eigenvalue, the trace or eps_zz at
// 0) are skipped: the functions are not differentiable there.

#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "ConstitutiveFunctions.h"
#include "MaterialModel.h"
#include "SpectrumDecomposition.h"

using namespace dealii;
using namespace PhaseField;
namespace sd = usr_spectrum_decomposition;

namespace
{
  unsigned int n_checks   = 0;
  unsigned int n_failures = 0;

  // |analytic - fd| <= tol * scale; prints the failures only
  void
  check(const std::string &name,
        const double       analytic,
        const double       fd,
        const double       scale,
        const double       tol)
  {
    ++n_checks;
    const double error = std::abs(analytic - fd) / scale;
    if (!(error <= tol))
      {
        ++n_failures;
        std::cout << "  FAIL " << name << ": analytic " << analytic
                  << ", finite difference " << fd << ", error " << error
                  << " (relative to " << scale << ", tolerance " << tol << ")"
                  << std::endl;
      }
  }

  // random strains near a kink are drawn again, at most this often
  constexpr unsigned int max_draws = 10000;

  void
  fail_draws(const std::string &tag, const unsigned int n)
  {
    ++n_checks;
    ++n_failures;
    std::cout << "  FAIL " << tag << ": only " << n << " of " << max_draws
              << " random strains away from the kinks (test setup)"
              << std::endl;
  }

  // unit directions of the symmetric tensors: E(i,j) = E(j,i) = 1
  template <int dim>
  std::vector<SymmetricTensor<2, dim>>
  symmetric_directions()
  {
    std::vector<SymmetricTensor<2, dim>> directions;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = i; j < dim; ++j)
        {
          SymmetricTensor<2, dim> e;
          e[i][j] = 1.0;
          directions.push_back(e);
        }
    return directions;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  random_strain(std::mt19937 &generator, const double magnitude)
  {
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    SymmetricTensor<2, dim>                strain;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = i; j < dim; ++j)
        strain[i][j] = magnitude * uniform(generator);
    return strain;
  }

  template <int dim>
  Vector<double>
  eigenvalues_of(const SymmetricTensor<2, dim> &strain)
  {
    Vector<double>              eigenvalues(dim);
    std::vector<Tensor<1, dim>> eigenvectors(dim);
    sd::spectrum_decomposition<dim>(strain, eigenvalues, eigenvectors);
    return eigenvalues;
  }

  // ---------------------------------------------------------------- A1

  template <int dim>
  void
  split_strain(const SymmetricTensor<2, dim> &strain,
               SymmetricTensor<2, dim>       &positive,
               SymmetricTensor<2, dim>       &negative)
  {
    Vector<double>              eigenvalues(dim);
    std::vector<Tensor<1, dim>> eigenvectors(dim);
    sd::spectrum_decomposition<dim>(strain, eigenvalues, eigenvectors);
    positive = sd::positive_tensor(eigenvalues, eigenvectors);
    negative = sd::negative_tensor(eigenvalues, eigenvectors);
  }

  template <int dim>
  void
  check_projectors_at(const SymmetricTensor<2, dim> &strain,
                      const std::string             &label)
  {
    Vector<double>              eigenvalues(dim);
    std::vector<Tensor<1, dim>> eigenvectors(dim);
    sd::spectrum_decomposition<dim>(strain, eigenvalues, eigenvectors);
    SymmetricTensor<4, dim> P_positive, P_negative;
    sd::positive_negative_projectors(eigenvalues,
                                     eigenvectors,
                                     P_positive,
                                     P_negative);

    const SymmetricTensor<4, dim> sum = P_positive + P_negative;
    const SymmetricTensor<4, dim> identity =
      identity_tensor<dim>(); // symmetric identity
    double max_sum_error = 0.0;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          for (unsigned int l = 0; l < dim; ++l)
            max_sum_error =
              std::max(max_sum_error,
                       std::abs(sum[i][j][k][l] - identity[i][j][k][l]));
    check(label + " P+ + P- = I", 0.0, max_sum_error, 1.0, 1e-12);

    const double h = 1e-6 * strain.norm();
    for (const auto &direction : symmetric_directions<dim>())
      {
        SymmetricTensor<2, dim> plus_p, plus_n, minus_p, minus_n;
        split_strain<dim>(strain + h * direction, plus_p, plus_n);
        split_strain<dim>(strain - h * direction, minus_p, minus_n);
        const SymmetricTensor<2, dim> fd_p = (plus_p - minus_p) / (2 * h);
        const SymmetricTensor<2, dim> fd_n = (plus_n - minus_n) / (2 * h);
        const SymmetricTensor<2, dim> an_p = P_positive * direction;
        const SymmetricTensor<2, dim> an_n = P_negative * direction;
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = i; j < dim; ++j)
            {
              check(label + " P+", an_p[i][j], fd_p[i][j], 1.0, 1e-6);
              check(label + " P-", an_n[i][j], fd_n[i][j], 1.0, 1e-6);
            }
      }
  }

  template <int dim>
  void
  test_projectors(std::mt19937 &generator)
  {
    const std::string tag = "A1 " + std::to_string(dim) + "D";
    unsigned int      n   = 0;
    for (unsigned int draws = 0; n < 50; ++draws)
      {
        if (draws == max_draws)
          {
            fail_draws(tag, n);
            return;
          }
        const SymmetricTensor<2, dim> strain =
          random_strain<dim>(generator, 1e-3);
        const Vector<double> eigenvalues = eigenvalues_of(strain);
        bool                 near_kink   = false;
        for (unsigned int a = 0; a < dim; ++a)
          near_kink |= std::abs(eigenvalues[a]) < 0.05 * strain.norm();
        if (near_kink)
          continue;
        check_projectors_at<dim>(strain, tag + " random");
        ++n;
      }

    // repeated eigenvalues (the projector uses the limit v_ab = H there)
    SymmetricTensor<2, dim> strain;
    for (const double sign : {1.0, -1.0})
      {
        strain = 0;
        for (unsigned int i = 0; i < dim; ++i)
          strain[i][i] = sign * 1e-3;
        check_projectors_at<dim>(strain, tag + " all equal");
        if (dim == 3)
          {
            strain[2][2] = -sign * 0.5e-3;
            check_projectors_at<dim>(strain, tag + " two equal");
          }
      }
  }

  // ---------------------------------------------------------------- A2

  struct SplitCase
  {
    std::string      name;
    bool             plane_stress;
    PlaneStressSplit split;
  };

  template <int dim>
  void
  test_material(std::mt19937 &generator, const SplitCase &split_case)
  {
    auto mp              = std::make_shared<MaterialParameters>();
    mp->lame_lambda      = 121.15e3;
    mp->lame_mu          = 80.77e3;
    mp->length_scale     = 0.01;
    mp->gc               = 2.7e-3; // a1 ~ 0.4, g(0.3) ~ 0.75
    mp->viscosity        = 1e-3;
    mp->residual_k       = 1e-3; // visible in the checks
    mp->tensile_strength = 400.0;
    mp->p                = 2.5;
    mp->a2               = 0.1748;
    mp->a3               = 0.0;
    mp->set_derived_quantities(PhasefieldModel::PFCZM);

    MaterialModelSettings settings;
    settings.phasefield_model   = PhasefieldModel::PFCZM;
    settings.plane_stress       = split_case.plane_stress;
    settings.plane_stress_split = split_case.split;

    const double         d = 0.3, d_previous = 0.25, dt = 1.0;
    const Tensor<1, dim> grad_d;

    LinearIsotropicElasticityAdditiveSplit<dim> material(mp);
    const auto evaluate = [&](const SymmetricTensor<2, dim> &strain) {
      material.update_material_data(
        strain, d, grad_d, d_previous, dt, settings);
    };

    const std::string tag = "A2 " + split_case.name;
    unsigned int      n   = 0;
    for (unsigned int draws = 0; n < 50; ++draws)
      {
        if (draws == max_draws)
          {
            fail_draws(tag, n);
            return;
          }
        const SymmetricTensor<2, dim> strain =
          random_strain<dim>(generator, 1e-3);
        const double size = strain.norm();

        // kinks: eigenvalues, 3D trace (with eps_zz) and eps_zz
        evaluate(strain);
        const double g_k = (1.0 - mp->residual_k) *
                             degradation_function(d,
                                                  mp->p,
                                                  material.get_a1(),
                                                  mp->a2,
                                                  mp->a3,
                                                  settings.phasefield_model) +
                           mp->residual_k;
        const bool split_3d = dim == 2 && split_case.plane_stress &&
                              split_case.split == PlaneStressSplit::three_d;
        const double eps_zz = split_3d ? plane_stress_eps_zz(trace(strain),
                                                             g_k,
                                                             mp->lame_lambda,
                                                             mp->lame_mu) :
                                         0.0;
        const Vector<double> eigenvalues = eigenvalues_of(strain);
        bool near_kink = std::abs(trace(strain) + eps_zz) < 0.05 * size ||
                         (split_3d && std::abs(eps_zz) < 0.05 * size);
        for (unsigned int a = 0; a < dim; ++a)
          near_kink |= std::abs(eigenvalues[a]) < 0.05 * size;
        if (near_kink)
          continue;
        ++n;

        const SymmetricTensor<2, dim> stress  = material.get_cauchy_stress();
        const SymmetricTensor<4, dim> tangent = material.get_mechanical_C();
        const double                  scale_stress  = stress.norm();
        const double                  scale_tangent = tangent.norm();

        const double h = 1e-6 * size;
        for (const auto &direction : symmetric_directions<dim>())
          {
            evaluate(strain + h * direction);
            const double psi_plus = material.get_total_strain_energy();
            const SymmetricTensor<2, dim> stress_plus =
              material.get_cauchy_stress();
            evaluate(strain - h * direction);
            const double psi_minus = material.get_total_strain_energy();
            const SymmetricTensor<2, dim> stress_minus =
              material.get_cauchy_stress();

            // sigma : E = d psi / d eps : E
            check(tag + " stress",
                  stress * direction,
                  (psi_plus - psi_minus) / (2 * h),
                  scale_stress,
                  1e-6);

            const SymmetricTensor<2, dim> fd_tangent =
              (stress_plus - stress_minus) / (2 * h);
            const SymmetricTensor<2, dim> an_tangent = tangent * direction;
            for (unsigned int i = 0; i < dim; ++i)
              for (unsigned int j = i; j < dim; ++j)
                check(tag + " tangent",
                      an_tangent[i][j],
                      fd_tangent[i][j],
                      scale_tangent,
                      1e-6);
          }
      }
  }

  // ---------------------------------------------------------------- A3

  void
  test_phasefield_functions()
  {
    struct ModelCase
    {
      std::string     name;
      PhasefieldModel model;
      double          p, a1, a2, a3;
    };
    const std::vector<ModelCase> cases = {
      {"AT1", PhasefieldModel::AT1, 2.0, 0.0, 0.0, 0.0},
      {"AT2", PhasefieldModel::AT2, 2.0, 0.0, 0.0, 0.0},
      {"AT1-cohesive", PhasefieldModel::AT1_cohesive, 2.0, 5.0, -0.5, 0.0},
      {"PFCZM linear", PhasefieldModel::PFCZM, 2.0, 50.0, -0.5, 0.0},
      {"PFCZM exponential", PhasefieldModel::PFCZM, 2.5, 50.0, 0.1748, 0.0},
      {"PFCZM p = 1", PhasefieldModel::PFCZM, 1.0, 50.0, -0.5, 0.2}};

    const double h = 1e-6;
    for (const auto &c : cases)
      for (const double d : {0.05, 0.3, 0.6, 0.9, 0.99})
        {
          const std::string tag = "A3 " + c.name;
          const auto        g   = [&](const double x) {
            return degradation_function(x, c.p, c.a1, c.a2, c.a3, c.model);
          };
          const auto g1 = [&](const double x) {
            return degradation_function_derivative(
              x, c.p, c.a1, c.a2, c.a3, c.model);
          };
          const double g2 = degradation_function_2nd_order_derivative(
            d, c.p, c.a1, c.a2, c.a3, c.model);
          check(tag + " g'",
                g1(d),
                (g(d + h) - g(d - h)) / (2 * h),
                std::max(1.0, std::abs(g1(d))),
                1e-6);
          check(tag + " g''",
                g2,
                (g1(d + h) - g1(d - h)) / (2 * h),
                std::max(1.0, std::abs(g2)),
                1e-6);

          const auto alpha = [&](const double x) {
            return phasefield_geometry_function(x, c.model);
          };
          const auto alpha1 = [&](const double x) {
            return phasefield_geometry_function_derivative(x, c.model);
          };
          const double alpha2 =
            phasefield_geometry_function_2nd_order_derivative(d, c.model);
          check(tag + " alpha'",
                alpha1(d),
                (alpha(d + h) - alpha(d - h)) / (2 * h),
                1.0,
                1e-6);
          check(tag + " alpha''",
                alpha2,
                (alpha1(d + h) - alpha1(d - h)) / (2 * h),
                1.0,
                1e-6);
        }
  }

  // sigma_zz(eps_zz) = 0 for the root of plane_stress_eps_zz
  void
  test_plane_stress_eps_zz(std::mt19937 &generator)
  {
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    const double                           lambda = 121.15e3, mu = 80.77e3;
    for (unsigned int n = 0; n < 200; ++n)
      {
        const double t = (n % 50 == 0) ? 0.0 : 1e-3 * uniform(generator);
        const double g = (n % 7 == 0) ? 0.0 : 0.5 * (1.0 + uniform(generator));
        const double e = plane_stress_eps_zz(t, g, lambda, mu);
        const double sigma_zz =
          g * (lambda * std::fmax(t + e, 0.0) + 2 * mu * std::fmax(e, 0.0)) +
          lambda * std::fmin(t + e, 0.0) + 2 * mu * std::fmin(e, 0.0);
        check("A3 plane_stress_eps_zz sigma_zz = 0",
              0.0,
              sigma_zz,
              (lambda + 2 * mu) * 1e-3,
              1e-12);
      }
  }
} // namespace

int
main()
{
  std::mt19937 generator(20261211);

  const auto run = [](const std::string &name, const auto &test) {
    const unsigned int failures_before = n_failures;
    const unsigned int checks_before   = n_checks;
    test();
    std::cout << (n_failures == failures_before ? "PASS " : "FAIL ") << name
              << " (" << n_checks - checks_before << " checks, "
              << n_failures - failures_before << " failed)" << std::endl;
  };

  run("A1 projectors 2D", [&] { test_projectors<2>(generator); });
  run("A1 projectors 3D", [&] { test_projectors<3>(generator); });
  run("A2 material 3D", [&] {
    test_material<3>(generator, {"3D", false, PlaneStressSplit::in_plane});
  });
  run("A2 material plane strain", [&] {
    test_material<2>(generator,
                     {"plane strain", false, PlaneStressSplit::in_plane});
  });
  run("A2 material plane stress, in-plane split", [&] {
    test_material<2>(
      generator, {"plane stress in-plane", true, PlaneStressSplit::in_plane});
  });
  run("A2 material plane stress, 3D split", [&] {
    test_material<2>(generator,
                     {"plane stress 3D", true, PlaneStressSplit::three_d});
  });
  run("A3 phase-field functions", [] { test_phasefield_functions(); });
  run("A3 plane_stress_eps_zz", [&] { test_plane_stress_eps_zz(generator); });

  std::cout << n_checks << " checks, " << n_failures << " failed" << std::endl;
  return n_failures == 0 ? 0 : 1;
}
