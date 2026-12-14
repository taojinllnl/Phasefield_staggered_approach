/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Pseudo-time of the load stepping: current time, step size and load
// magnitude from the prm table "Time intervals"

#ifndef PHASEFIELD_TIME_H
#define PHASEFIELD_TIME_H

#include <deal.II/base/exceptions.h>

#include <array>
#include <vector>

namespace PhaseField
{
  using namespace dealii;

  class Time
  {
  public:
    Time(const double time_end)
      : m_timestep(0)
      , m_time_current(0.0)
      , m_time_end(time_end)
      , m_delta_t(0.0)
      , m_magnitude(1.0)
    {}

    virtual ~Time() = default;

    double
    current() const
    {
      return m_time_current;
    }
    double
    end() const
    {
      return m_time_end;
    }
    double
    get_delta_t() const
    {
      return m_delta_t;
    }
    double
    get_magnitude() const
    {
      return m_magnitude;
    }
    unsigned int
    get_timestep() const
    {
      return m_timestep;
    }
    // state after time step `timestep` (restart from a checkpoint)
    void
    restore(const unsigned int timestep,
            const double       time_current,
            const double       delta_t,
            const double       magnitude)
    {
      m_timestep     = timestep;
      m_time_current = time_current;
      m_delta_t      = delta_t;
      m_magnitude    = magnitude;
    }

    void
    increment(const std::vector<std::array<double, 4>> &time_table)
    {
      double t_1, t_delta, t_magnitude;
      for (const auto &time_group : time_table)
        {
          t_1         = time_group[1];
          t_delta     = time_group[2];
          t_magnitude = time_group[3];

          if (m_time_current < t_1 - 1.0e-6 * t_delta)
            {
              m_delta_t   = t_delta;
              m_magnitude = t_magnitude;
              break;
            }
        }

      m_time_current += m_delta_t;
      ++m_timestep;
    }

  private:
    unsigned int m_timestep;
    double       m_time_current;
    const double m_time_end;
    double       m_delta_t;
    double       m_magnitude;
  };
} // namespace PhaseField

#endif // PHASEFIELD_TIME_H
