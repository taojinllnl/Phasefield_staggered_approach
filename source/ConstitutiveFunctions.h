/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Pointwise model functions: body force, eps_zz of the 3D plane-stress split,
// degradation function g and crack geometric function alpha with their
// derivatives

#ifndef PHASEFIELD_CONSTITUTIVEFUNCTIONS_H
#define PHASEFIELD_CONSTITUTIVEFUNCTIONS_H

#include <deal.II/base/exceptions.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <cmath>
#include <vector>

#include "Selections.h"

namespace PhaseField
{
  using namespace dealii;

  // body force
  template <int dim>
  void
  right_hand_side(const std::vector<Point<dim>> &points,
                  std::vector<Tensor<1, dim>>   &values,
                  const double                   fx,
                  const double                   fy,
                  const double                   fz)
  {
    Assert(values.size() == points.size(),
           ExcDimensionMismatch(values.size(), points.size()));
    Assert(dim >= 2, ExcNotImplemented());

    for (unsigned int point_n = 0; point_n < points.size(); ++point_n)
      {
        if (dim == 2)
          {
            values[point_n][0] = fx;
            values[point_n][1] = fy;
          }
        else
          {
            values[point_n][0] = fx;
            values[point_n][1] = fy;
            values[point_n][2] = fz;
          }
      }
  }

  // eps_zz of 2D plane stress with the 3D spectral split, from
  //   sigma_zz(e) = g (lambda <t + e>_+ + 2 mu <e>_+)
  //               + lambda <t + e>_- + 2 mu <e>_- = 0,
  // t = trace of the in-plane strain, g = degradation (with residual
  // stiffness), lambda >= 0, mu > 0. sigma_zz is piecewise linear in e with
  // kinks at e = 0 and e = -t and non-decreasing, so the root is found
  // exactly. It lies on the middle interval between the kinks (the trace
  // t + e and e have opposite signs: if both were positive sigma_zz > 0, if
  // both negative sigma_zz < 0). The two early returns only cover the cases
  // in which the middle interval does not give the root by interpolation:
  //  - t = 0: both kinks at e = 0, sigma_zz(0) = 0, root e = 0;
  //  - g = 0 (residual stiffness k = 0 and d = 1): sigma_zz = 0 for all
  //    e >= max(0, -t), so the root is not unique; any root gives the same
  //    in-plane stress, the kink is returned.
  // (With lambda = 0 and t < 0 the first one also returns the root e = 0.)
  inline double
  plane_stress_eps_zz(const double t,
                      const double g,
                      const double lambda,
                      const double mu)
  {
    const auto sigma_zz = [&](const double e) {
      return g * (lambda * std::fmax(t + e, 0.0) + 2 * mu * std::fmax(e, 0.0)) +
             lambda * std::fmin(t + e, 0.0) + 2 * mu * std::fmin(e, 0.0);
    };
    const double e1 = std::fmin(0.0, -t), e2 = std::fmax(0.0, -t);
    const double s1 = sigma_zz(e1), s2 = sigma_zz(e2);
    if (s1 >= 0.0) // t = 0: s1 = 0, returns e1 = 0
      return e1 - s1 / (lambda + 2 * mu);
    if (s2 <= 0.0) // g = 0: s2 = 0, returns e2
      {
        const double slope = g * (lambda + 2 * mu);
        return slope > 0.0 ? e2 - s2 / slope : e2;
      }
    // the normal case: s1 < 0 < s2, e1 < e2, sigma_zz linear in between
    return e1 - s1 * (e2 - e1) / (s2 - s1);
  }

  // various phase-field models (AT1, AT2, PFCZM); the switches list every
  // model, so -Wswitch flags a model that is added but not handled
  inline double
  degradation_function(const double          d,
                       const double          p,
                       const double          a1,
                       const double          a2,
                       const double          a3,
                       const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT2:
          return (1.0 - d) * (1.0 - d);
        case PhasefieldModel::AT1_cohesive:
        case PhasefieldModel::PFCZM:
          {
            const double f1 = std::pow(std::abs(1 - d), p);
            const double f2 =
              f1 + a1 * d + a1 * a2 * d * d + a1 * a3 * d * d * d;
            return f1 / f2;
          }
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  degradation_function_derivative(const double          d,
                                  const double          p,
                                  const double          a1,
                                  const double          a2,
                                  const double          a3,
                                  const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT2:
          return 2.0 * (d - 1.0);
        case PhasefieldModel::AT1_cohesive:
        case PhasefieldModel::PFCZM:
          {
            // f1 = |1 - d|^p, so f1' = -p sign(1 - d) |1 - d|^(p - 1) (the
            // sign matters for d > 1, i.e. without an upper bound on d)
            const double sign_1_d = (d > 1.0) ? -1.0 : 1.0;
            const double f1       = std::pow(std::abs(1 - d), p);
            const double f2 =
              f1 + a1 * d + a1 * a2 * d * d + a1 * a3 * d * d * d;
            const double f1_1 =
              (-p) * sign_1_d * std::pow(std::abs(1 - d), p - 1);
            const double f2_1 =
              f1_1 + a1 + 2 * a1 * a2 * d + 3 * a1 * a3 * d * d;
            return (f1_1 * f2 - f1 * f2_1) / (f2 * f2);
          }
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  degradation_function_2nd_order_derivative(const double          d,
                                            const double          p,
                                            const double          a1,
                                            const double          a2,
                                            const double          a3,
                                            const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT2:
          return 2.0;
        case PhasefieldModel::AT1_cohesive:
        case PhasefieldModel::PFCZM:
          {
            // f1 = |1 - d|^p: f1' = -p sign(1 - d) |1 - d|^(p - 1),
            // f1'' = p (p - 1) |1 - d|^(p - 2); for p = 1, f1'' = 0 exactly
            // (the power alone would give 0 * inf = NaN at d = 1)
            const double sign_1_d = (d > 1.0) ? -1.0 : 1.0;
            const double f1       = std::pow(std::abs(1 - d), p);
            const double f2 =
              f1 + a1 * d + a1 * a2 * d * d + a1 * a3 * d * d * d;
            const double f1_1 =
              (-p) * sign_1_d * std::pow(std::abs(1 - d), p - 1);
            const double f2_1 =
              f1_1 + a1 + 2 * a1 * a2 * d + 3 * a1 * a3 * d * d;
            const double f1_2 =
              (p == 1.0) ? 0.0 : p * (p - 1) * std::pow(std::abs(1 - d), p - 2);
            const double f2_2 = f1_2 + 2 * a1 * a2 + 6 * a1 * a3 * d;
            const double f3   = f1_1 * f2 - f1 * f2_1;
            const double f4   = f2 * f2;
            const double f3_1 = f1_2 * f2 - f1 * f2_2;
            const double f4_1 = 2 * f2 * f2_1;
            return (f3_1 * f4 - f3 * f4_1) / (f4 * f4);
          }
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  phasefield_geometry_function(const double d, const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT2:
          return d * d;
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT1_cohesive:
          return d;
        case PhasefieldModel::PFCZM:
          return 2.0 * d - d * d;
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  phasefield_geometry_function_derivative(const double          d,
                                          const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT2:
          return 2.0 * d;
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT1_cohesive:
          return 1.0;
        case PhasefieldModel::PFCZM:
          return 2.0 * (1 - d);
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  phasefield_geometry_function_2nd_order_derivative(const double          d,
                                                    const PhasefieldModel model)
  {
    (void)d;
    switch (model)
      {
        case PhasefieldModel::AT2:
          return 2.0;
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT1_cohesive:
          return 0.0;
        case PhasefieldModel::PFCZM:
          return -2.0;
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }

  inline double
  phasefield_coefficient_constant(const PhasefieldModel model)
  {
    switch (model)
      {
        case PhasefieldModel::AT2:
          return 2.0;
        case PhasefieldModel::AT1:
        case PhasefieldModel::AT1_cohesive:
          return 8.0 / 3;
        case PhasefieldModel::PFCZM:
          return 4 * std::atan(1);
      }
    AssertThrow(false, ExcInternalError());
    return 0.0;
  }
} // namespace PhaseField

#endif // PHASEFIELD_CONSTITUTIVEFUNCTIONS_H
