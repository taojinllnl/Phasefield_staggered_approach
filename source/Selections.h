/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Choices of the selection entries of the prm file (enum classes with their
// prm texts) and small text helpers for the log

#ifndef PHASEFIELD_SELECTIONS_H
#define PHASEFIELD_SELECTIONS_H

#include <deal.II/base/exceptions.h>

#include <array>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

namespace PhaseField
{
  using namespace dealii;

  // Choices of the selection entries of the prm file. Each enum has one
  // table of (value, prm text) pairs, SelectionNames<Enum>::table, used to
  // build the entry's Patterns::Selection, to parse it and to print it.
  enum class PhasefieldModel
  {
    AT1,
    AT1_cohesive,
    AT2,
    PFCZM
  };

  enum class RefinementStrategy
  {
    pre_refine,
    adaptive_refine
  };

  enum class PhasefieldLowerBound
  {
    none,
    zero,
    previous_step
  };

  enum class PhasefieldUpperBound
  {
    none,
    one
  };

  enum class LinearSolverType
  {
    direct,
    CG
  };

  // preconditioner of CG
  enum class CGPreconditioner
  {
    jacobi,
    ssor
  };

  // spectral split for 2D plane stress: the 2D split of the in-plane strain
  // with lambda* = 2 mu lambda / (lambda + 2 mu), or the 3D split of the
  // strain with eps_zz from sigma_zz = 0
  enum class PlaneStressSplit
  {
    in_plane,
    three_d
  };

  // tangent of the phase-field Newton: exact, or convexified (the local
  // Hessian coefficient of N_i N_j clamped at 0, modified Newton)
  enum class PhasefieldTangent
  {
    exact,
    convexified
  };

  // convergence test of the staggered loop: residuals and increments below
  // their tolerances, the energy-based angle test, or a single staggered
  // iteration per step
  enum class ConvergenceCriterion
  {
    residual,
    energy,
    single_pass
  };

  // load history of the surface normal traction: scaled by t / t_end, or the
  // full value from the first step
  enum class LoadRamp
  {
    linear,
    constant
  };

  template <typename Enum>
  struct SelectionNames;

  template <>
  struct SelectionNames<PhasefieldModel>
  {
    static constexpr std::array<std::pair<PhasefieldModel, const char *>, 4>
      table{{{PhasefieldModel::AT1, "AT1"},
             {PhasefieldModel::AT1_cohesive, "AT1-Cohesive"},
             {PhasefieldModel::AT2, "AT2"},
             {PhasefieldModel::PFCZM, "PFCZM"}}};
  };

  template <>
  struct SelectionNames<RefinementStrategy>
  {
    static constexpr std::array<std::pair<RefinementStrategy, const char *>, 2>
      table{{{RefinementStrategy::pre_refine, "pre-refine"},
             {RefinementStrategy::adaptive_refine, "adaptive-refine"}}};
  };

  template <>
  struct SelectionNames<PhasefieldLowerBound>
  {
    static constexpr std::array<std::pair<PhasefieldLowerBound, const char *>,
                                3>
      table{{{PhasefieldLowerBound::none, "none"},
             {PhasefieldLowerBound::zero, "zero"},
             {PhasefieldLowerBound::previous_step, "previous step"}}};
  };

  template <>
  struct SelectionNames<PhasefieldUpperBound>
  {
    static constexpr std::array<std::pair<PhasefieldUpperBound, const char *>,
                                2>
      table{{{PhasefieldUpperBound::none, "none"},
             {PhasefieldUpperBound::one, "one"}}};
  };

  template <>
  struct SelectionNames<PlaneStressSplit>
  {
    static constexpr std::array<std::pair<PlaneStressSplit, const char *>, 2>
      table{{{PlaneStressSplit::in_plane, "in-plane"},
             {PlaneStressSplit::three_d, "3D"}}};
  };

  template <>
  struct SelectionNames<PhasefieldTangent>
  {
    static constexpr std::array<std::pair<PhasefieldTangent, const char *>, 2>
      table{{{PhasefieldTangent::exact, "exact"},
             {PhasefieldTangent::convexified, "convexified"}}};
  };

  template <>
  struct SelectionNames<ConvergenceCriterion>
  {
    static constexpr std::array<std::pair<ConvergenceCriterion, const char *>,
                                3>
      table{{{ConvergenceCriterion::residual, "Residual"},
             {ConvergenceCriterion::energy, "Energy"},
             {ConvergenceCriterion::single_pass, "SinglePass"}}};
  };

  template <>
  struct SelectionNames<LoadRamp>
  {
    static constexpr std::array<std::pair<LoadRamp, const char *>, 2> table{
      {{LoadRamp::linear, "linear"}, {LoadRamp::constant, "constant"}}};
  };

  template <>
  struct SelectionNames<LinearSolverType>
  {
    static constexpr std::array<std::pair<LinearSolverType, const char *>, 2>
      table{
        {{LinearSolverType::direct, "Direct"}, {LinearSolverType::CG, "CG"}}};
  };

  template <>
  struct SelectionNames<CGPreconditioner>
  {
    static constexpr std::array<std::pair<CGPreconditioner, const char *>, 2>
      table{{{CGPreconditioner::jacobi, "Jacobi"},
             {CGPreconditioner::ssor, "SSOR"}}};
  };

  // "AT1|AT1-Cohesive|..." for Patterns::Selection
  template <typename Enum>
  std::string
  selection_pattern()
  {
    std::string pattern;
    for (const auto &[value, name] : SelectionNames<Enum>::table)
      pattern += (pattern.empty() ? "" : "|") + std::string(name);
    return pattern;
  }

  // the prm text of a choice (for the log)
  template <typename Enum>
  std::string
  selection_name(const Enum choice)
  {
    for (const auto &[value, name] : SelectionNames<Enum>::table)
      if (value == choice)
        return name;
    AssertThrow(false, ExcInternalError());
    return "";
  }

  // the choice of a prm text (already checked by Patterns::Selection)
  template <typename Enum>
  Enum
  parse_selection(const std::string &text)
  {
    for (const auto &[value, name] : SelectionNames<Enum>::table)
      if (text == name)
        return value;
    AssertThrow(false,
                ExcMessage("Unknown choice \"" + text + "\" (expected one of " +
                           selection_pattern<Enum>() + ")"));
    return SelectionNames<Enum>::table[0].first;
  }

  // a number for the log, 6 significant digits (std::to_string gives a
  // fixed 6 decimals)
  inline std::string
  number_text(const double x)
  {
    std::ostringstream text;
    text << std::setprecision(6) << x;
    return text.str();
  }
} // namespace PhaseField

#endif // PHASEFIELD_SELECTIONS_H
