/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Solver: VTU/pvd output, history files, checkpoint I/O, log table and
// parameter echo

#include "PhaseFieldSplitSolve.h"

namespace PhaseField
{
  using namespace dealii;

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::output_results() const
  {
    TimerOutput::Scope timer_section(m_timer, "Output results");

    DataOutWithFullTensors<dim> data_out;

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
      data_component_interpretation_u(
        dim, DataComponentInterpretation::component_is_part_of_vector);

    std::vector<std::string> solution_name_u(dim, "displacement");

    data_out.add_data_vector(m_dof_handler_u,
                             m_solution_u,
                             solution_name_u,
                             data_component_interpretation_u);

    data_out.add_data_vector(m_dof_handler_d, m_solution_d, "phase_field");

    Vector<double> cell_material_id(m_triangulation.n_active_cells());
    // output material ID for each cell
    for (const auto &cell : m_triangulation.active_cell_iterators())
      {
        cell_material_id(cell->active_cell_index()) = cell->material_id();
      }
    data_out.add_data_vector(cell_material_id, "material_id");

    // Stress: cell-local L2 projection of the quadrature point values onto
    // FE_DGQ (no smoothing across cells, so no overshoot at the crack band),
    // all components in one pass over the cells. Stress as a full 3 x 3
    // tensor also in 2D (zz = sigma_zz: non-zero for plane strain, 0 for
    // plane stress; xz, yz, zx, zy = 0), so ParaView's invariants and von
    // Mises stress are correct.
    CellwiseL2ProjectionDG<dim> projection(m_parameters.m_poly_degree,
                                           m_qf_cell);
    const FE_DGQ<dim>          &fe_dg = projection.get_fe();

    const unsigned int  n_stress = 9; // row-major, xx, xy, xz, yx, ...
    const FESystem<dim> fe_stress(fe_dg, n_stress);
    DoFHandler<dim>     dof_handler_stress(m_triangulation);
    dof_handler_stress.distribute_dofs(fe_stress);

    Vector<double> stress_field(dof_handler_stress.n_dofs());

    // columns: stress components
    FullMatrix<double> qp_values(m_n_q_points, n_stress);
    FullMatrix<double> nodal_values(fe_dg.n_dofs_per_cell(), n_stress);
    Vector<double>     cell_stress_values(fe_stress.n_dofs_per_cell());

    // FESystem numbering: local dof l is node `base` of component `comp`
    const auto fill_cell_values =
      [&nodal_values](const FESystem<dim> &fe,
                      const unsigned int   first_column,
                      Vector<double>      &cell_values) {
        for (unsigned int l = 0; l < fe.n_dofs_per_cell(); ++l)
          {
            const auto [comp, base] = fe.system_to_component_index(l);
            cell_values(l)          = nodal_values(base, first_column + comp);
          }
      };

    for (const auto &cell_stress : dof_handler_stress.active_cell_iterators())
      {
        const std::vector<std::shared_ptr<const PointHistory<dim>>> lqph =
          m_quadrature_point_history.get_data(cell_stress);
        for (unsigned int q = 0; q < m_n_q_points; ++q)
          {
            const SymmetricTensor<2, dim> stress = lqph[q]->get_cauchy_stress();
            for (unsigned int i = 0; i < 3; ++i)
              for (unsigned int j = 0; j < 3; ++j)
                qp_values(q, i * 3 + j) =
                  (i < dim && j < dim) ? stress[i][j] : 0.0;
            if (dim == 2)
              qp_values(q, 8) = lqph[q]->get_stress_zz();
          }

        projection.reinit(cell_stress).mmult(nodal_values, qp_values);

        fill_cell_values(fe_stress, 0, cell_stress_values);
        cell_stress->set_dof_values(cell_stress_values, stress_field);
      }

    data_out.add_data_vector(
      dof_handler_stress,
      stress_field,
      DataOutWithFullTensors<dim>::component_names("cauchy_stress"),
      std::vector<DataComponentInterpretation::DataComponentInterpretation>(
        n_stress, DataComponentInterpretation::component_is_scalar));
    data_out.declare_full_tensor("cauchy_stress");

    data_out.build_patches(m_parameters.m_poly_degree);

    const std::string base_name = "Solution-" + std::to_string(dim) + "d";
    const std::string vtu_name =
      base_name + "-" + Utilities::int_to_string(m_time.get_timestep(), 4) +
      ".vtu";
    std::ofstream output(vtu_output_path(vtu_name));
    data_out.write_vtu(output);

    // .pvd record with the (pseudo-)time of every written file, rewritten
    // after each output so that it is valid while the run is going; it lies
    // next to the .vtu files, so the file names in it are relative to it
    m_vtu_times_and_names.emplace_back(m_time.current(), vtu_name);
    std::ofstream pvd_output(vtu_output_path(base_name + ".pvd"));
    DataOutBase::write_pvd_record(pvd_output, m_vtu_times_and_names);
  }

  template <int dim>
  std::string
  PhaseFieldSplitSolve<dim>::vtu_output_path(const std::string &file_name) const
  {
    if (m_parameters.m_vtu_output_directory.empty())
      return file_name;
    return (std::filesystem::path(m_parameters.m_vtu_output_directory) /
            file_name)
      .string();
  }

  // Binary checkpoint (native byte order, same machine type expected):
  // header (version, dimension, sizes for the consistency checks), time
  // state, run statistics and counters of the summary, the solutions of
  // this and the previous step, the history variable H at every quadrature
  // point, and the energy, reaction-force and .vtu histories. All other
  // quadrature-point data are recomputed from the solutions on restart.
  namespace checkpoint_io
  {
    constexpr char         magic[] = "PF-UD-CHECKPOINT";
    constexpr unsigned int version = 1;

    template <typename T>
    void
    write(std::ostream &out, const T &value)
    {
      static_assert(std::is_trivially_copyable_v<T>);
      out.write(reinterpret_cast<const char *>(&value), sizeof(T));
    }

    template <typename T>
    T
    read(std::istream &in)
    {
      static_assert(std::is_trivially_copyable_v<T>);
      T value;
      in.read(reinterpret_cast<char *>(&value), sizeof(T));
      AssertThrow(in, ExcMessage("Checkpoint file is truncated."));
      return value;
    }

    inline void
    write_doubles(std::ostream &out, const double *data, const std::size_t n)
    {
      write<std::uint64_t>(out, n);
      out.write(reinterpret_cast<const char *>(data), n * sizeof(double));
    }

    inline std::vector<double>
    read_doubles(std::istream &in)
    {
      std::vector<double> data(read<std::uint64_t>(in));
      in.read(reinterpret_cast<char *>(data.data()),
              data.size() * sizeof(double));
      AssertThrow(in, ExcMessage("Checkpoint file is truncated."));
      return data;
    }

    inline void
    write_string(std::ostream &out, const std::string &text)
    {
      write<std::uint64_t>(out, text.size());
      out.write(text.data(), text.size());
    }

    inline std::string
    read_string(std::istream &in)
    {
      std::string text(read<std::uint64_t>(in), '\0');
      in.read(text.data(), text.size());
      AssertThrow(in, ExcMessage("Checkpoint file is truncated."));
      return text;
    }
  } // namespace checkpoint_io

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::write_checkpoint(const RunStatistics &statistics)
  {
    using namespace checkpoint_io;

    if (!m_parameters.m_checkpoint_directory.empty())
      std::filesystem::create_directories(m_parameters.m_checkpoint_directory);
    const std::string file_name =
      (std::filesystem::path(m_parameters.m_checkpoint_directory) /
       ("checkpoint-" + std::to_string(m_time.get_timestep()) + ".bin"))
        .string();
    // written under a temporary name and renamed when complete, so that a
    // crash while writing cannot leave a broken checkpoint behind
    const std::string temporary_name = file_name + ".tmp";
    {
      std::ofstream out(temporary_name, std::ios::binary);
      AssertThrow(out, ExcMessage("Cannot open " + temporary_name));

      out.write(magic, sizeof(magic));
      write<std::uint32_t>(out, version);
      write<std::uint32_t>(out, dim);
      write<std::uint64_t>(out, m_triangulation.n_active_cells());
      write<std::uint32_t>(out, m_n_q_points);
      write<std::uint64_t>(out, m_dof_handler_u.n_dofs());
      write<std::uint64_t>(out, m_dof_handler_d.n_dofs());

      write<std::uint32_t>(out, m_time.get_timestep());
      write<double>(out, m_time.current());
      write<double>(out, m_time.get_delta_t());
      write<double>(out, m_time.get_magnitude());

      for (const unsigned int counter :
           {statistics.total_outer_loop_iters,
            statistics.total_linear_solves,
            statistics.max_outer_loop_iters,
            statistics.max_outer_loop_timestep,
            m_n_damped_newton_steps_u,
            m_n_step_halvings_u,
            m_n_damped_newton_steps_d,
            m_n_step_halvings_d,
            m_n_line_search_skipped_d,
            m_n_anderson_rejected_residual,
            m_n_anderson_rejected_reversing,
            m_n_hanging_dofs_out_of_bounds_d,
            m_n_upper_limited_dofs_d,
            m_direct_solver_u.n_cholesky_factorizations(),
            m_direct_solver_u.n_lu_factorizations(),
            m_direct_solver_d.n_cholesky_factorizations(),
            m_direct_solver_d.n_lu_factorizations()})
        write<std::uint32_t>(out, counter);

      for (const Vector<double> *vector : {&m_solution_u,
                                           &m_solution_d,
                                           &m_solution_previous_u,
                                           &m_solution_previous_d})
        write_doubles(out, vector->data(), vector->size());

      std::vector<double> history;
      history.reserve(m_triangulation.n_active_cells() * m_n_q_points);
      for (const auto &cell : m_triangulation.active_cell_iterators())
        for (const auto &qph : m_quadrature_point_history.get_data(cell))
          history.push_back(qph->get_history_max_positive_strain_energy());
      write_doubles(out, history.data(), history.size());

      write<std::uint64_t>(out, m_history_energy.size());
      for (const auto &[time, energies] : m_history_energy)
        {
          write<double>(out, time);
          for (const double energy : energies)
            write<double>(out, energy);
        }

      write<std::uint64_t>(out, m_history_reaction_force.size());
      for (const auto &[time, force] : m_history_reaction_force)
        {
          write<double>(out, time);
          write_doubles(out, force.data(), force.size());
        }

      write<std::uint64_t>(out, m_vtu_times_and_names.size());
      for (const auto &[time, name] : m_vtu_times_and_names)
        {
          write<double>(out, time);
          write_string(out, name);
        }

      AssertThrow(out, ExcMessage("Writing " + temporary_name + " failed."));
    }
    std::filesystem::rename(temporary_name, file_name);
    m_logfile << "  Checkpoint written: " << file_name << std::endl;

    m_checkpoint_files_written.push_back(file_name);
    if (m_parameters.m_checkpoints_kept > 0 &&
        m_checkpoint_files_written.size() > m_parameters.m_checkpoints_kept)
      {
        std::filesystem::remove(m_checkpoint_files_written.front());
        m_checkpoint_files_written.erase(m_checkpoint_files_written.begin());
      }
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::read_checkpoint(RunStatistics &statistics)
  {
    using namespace checkpoint_io;

    const std::string &file_name = m_parameters.m_restart_file;
    std::ifstream      in(file_name, std::ios::binary);
    AssertThrow(in, ExcMessage("Cannot open the checkpoint " + file_name));

    char file_magic[sizeof(magic)];
    in.read(file_magic, sizeof(magic));
    AssertThrow(in && std::equal(magic, magic + sizeof(magic), file_magic),
                ExcMessage(file_name + " is not a checkpoint file."));
    const unsigned int file_version = read<std::uint32_t>(in);
    AssertThrow(file_version == version,
                ExcMessage("Checkpoint version " +
                           std::to_string(file_version) + ", expected " +
                           std::to_string(version) + "."));

    // the mesh is rebuilt from the parameter file: it must be the one of the
    // run that wrote the checkpoint
    const auto check = [&](const std::uint64_t expected,
                           const std::string  &what) {
      const std::uint64_t found = read<std::uint64_t>(in);
      AssertThrow(found == expected,
                  ExcMessage("Checkpoint " + file_name + ": " + what + " " +
                             std::to_string(found) + ", this run " +
                             std::to_string(expected) +
                             ". Mesh, finite elements and quadrature must be "
                             "those of the run that wrote it."));
    };
    AssertThrow(read<std::uint32_t>(in) == dim,
                ExcMessage("Checkpoint " + file_name +
                           " was written for another dimension."));
    check(m_triangulation.n_active_cells(), "active cells");
    AssertThrow(read<std::uint32_t>(in) == m_n_q_points,
                ExcMessage("Checkpoint " + file_name +
                           ": different number of quadrature points."));
    check(m_dof_handler_u.n_dofs(), "u DoFs");
    check(m_dof_handler_d.n_dofs(), "d DoFs");

    const unsigned int timestep     = read<std::uint32_t>(in);
    const double       time_current = read<double>(in);
    const double       delta_t      = read<double>(in);
    const double       magnitude    = read<double>(in);
    m_time.restore(timestep, time_current, delta_t, magnitude);

    std::array<unsigned int, 17> counters;
    for (unsigned int &counter : counters)
      counter = read<std::uint32_t>(in);
    statistics.total_outer_loop_iters  = counters[0];
    statistics.total_linear_solves     = counters[1];
    statistics.max_outer_loop_iters    = counters[2];
    statistics.max_outer_loop_timestep = counters[3];
    m_n_damped_newton_steps_u          = counters[4];
    m_n_step_halvings_u                = counters[5];
    m_n_damped_newton_steps_d          = counters[6];
    m_n_step_halvings_d                = counters[7];
    m_n_line_search_skipped_d          = counters[8];
    m_n_anderson_rejected_residual     = counters[9];
    m_n_anderson_rejected_reversing    = counters[10];
    m_n_hanging_dofs_out_of_bounds_d   = counters[11];
    m_n_upper_limited_dofs_d           = counters[12];
    m_direct_solver_u.add_restored_factorization_counts(counters[13],
                                                        counters[14]);
    m_direct_solver_d.add_restored_factorization_counts(counters[15],
                                                        counters[16]);

    // the previous-step vectors are sized only at the start of a time step
    // (assignment from the current ones), so size all of them here
    for (const auto &[vector, n_dofs] :
         {std::pair<Vector<double> *, types::global_dof_index>{
            &m_solution_u, m_dof_handler_u.n_dofs()},
          {&m_solution_d, m_dof_handler_d.n_dofs()},
          {&m_solution_previous_u, m_dof_handler_u.n_dofs()},
          {&m_solution_previous_d, m_dof_handler_d.n_dofs()}})
      {
        const std::vector<double> values = read_doubles(in);
        AssertThrow(values.size() == n_dofs,
                    ExcMessage("Checkpoint " + file_name +
                               ": wrong solution vector size."));
        vector->reinit(n_dofs);
        std::copy(values.begin(), values.end(), vector->begin());
      }

    // all quadrature-point data except H follow from the solutions (same
    // update as at the end of the step that wrote the checkpoint)
    {
      Vector<double> zero_delta_u(m_dof_handler_u.n_dofs());
      Vector<double> zero_delta_d(m_dof_handler_d.n_dofs());
      update_qph_incremental(zero_delta_u, zero_delta_d);
    }
    const std::vector<double> history = read_doubles(in);
    AssertThrow(history.size() ==
                  m_triangulation.n_active_cells() * m_n_q_points,
                ExcMessage("Checkpoint " + file_name +
                           ": wrong number of history values."));
    auto history_value = history.begin();
    for (const auto &cell : m_triangulation.active_cell_iterators())
      for (const auto &qph : m_quadrature_point_history.get_data(cell))
        qph->assign_history_variable(*history_value++);

    m_history_energy.resize(read<std::uint64_t>(in));
    for (auto &[time, energies] : m_history_energy)
      {
        time = read<double>(in);
        for (double &energy : energies)
          energy = read<double>(in);
      }

    m_history_reaction_force.resize(read<std::uint64_t>(in));
    for (auto &[time, force] : m_history_reaction_force)
      {
        time  = read<double>(in);
        force = read_doubles(in);
      }

    m_vtu_times_and_names.resize(read<std::uint64_t>(in));
    for (auto &[time, name] : m_vtu_times_and_names)
      {
        time = read<double>(in);
        name = read_string(in);
      }

    m_logfile << std::endl
              << "Restarted from " << file_name << " after time step "
              << timestep << " (t = " << std::scientific << std::setprecision(4)
              << time_current
              << "). The timer sections cover only this run; the summary "
                 "counts include the run that wrote the checkpoint."
              << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::write_history_data()
  {
    std::ofstream myfile_reaction_force("Reaction_force.hist");
    if (myfile_reaction_force.is_open())
      {
        myfile_reaction_force << 0.0 << "\t";
        if (dim == 2)
          myfile_reaction_force << 0.0 << "\t" << 0.0 << std::endl;
        if (dim == 3)
          myfile_reaction_force << 0.0 << "\t" << 0.0 << "\t" << 0.0
                                << std::endl;

        for (const auto &time_force : m_history_reaction_force)
          {
            myfile_reaction_force << time_force.first << "\t";
            if (dim == 2)
              myfile_reaction_force << time_force.second[0] << "\t"
                                    << time_force.second[1] << std::endl;
            if (dim == 3)
              myfile_reaction_force << time_force.second[0] << "\t"
                                    << time_force.second[1] << "\t"
                                    << time_force.second[2] << std::endl;
          }
        myfile_reaction_force.close();
      }
    else
      m_logfile << "Unable to open file";

    std::ofstream myfile_energy("Energy.hist");
    if (myfile_energy.is_open())
      {
        myfile_energy << std::fixed << std::setprecision(10) << std::scientific
                      << 0.0 << "\t" << 0.0 << "\t" << 0.0 << "\t" << 0.0
                      << std::endl;

        for (const auto &time_energy : m_history_energy)
          {
            myfile_energy << std::fixed << std::setprecision(10)
                          << std::scientific << time_energy.first << "\t"
                          << time_energy.second[0] << "\t"
                          << time_energy.second[1] << "\t"
                          << time_energy.second[2] << std::endl;
          }
        myfile_energy.close();
      }
    else
      m_logfile << "Unable to open file";
  }

  namespace LogTable
  {
    // column widths of the iteration table (characters)
    constexpr unsigned int indent       = 2;
    constexpr unsigned int label_width  = 6;
    constexpr unsigned int group_gap    = 3; // before each column group
    constexpr unsigned int column_gap   = 2; // within a group
    constexpr unsigned int its_width    = 5;
    constexpr unsigned int value_width  = 7; // 1.2e-03
    constexpr unsigned int energy_width = 12;
    // u- or d-Newton group: its, residual, increment
    constexpr unsigned int newton_width =
      group_gap + its_width + 2 * (column_gap + value_width);
    // residuals or increments of u, d
    constexpr unsigned int pair_width =
      group_gap + 2 * value_width + column_gap;
    constexpr unsigned int total_width = indent + label_width +
                                         2 * newton_width + 2 * pair_width +
                                         group_gap + energy_width;
  } // namespace LogTable

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::print_conv_rule()
  {
    m_logfile << std::string(LogTable::indent, ' ')
              << std::string(LogTable::total_width - LogTable::indent, '-')
              << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::print_conv_header()
  {
    using namespace LogTable;
    const std::string gap(group_gap, ' '), col(column_gap, ' ');
    print_conv_rule();
    m_logfile << std::string(indent, ' ') << std::right
              << std::setw(label_width) << "iter";
    for (const char *const field : {"u", "d"})
      m_logfile << gap << std::setw(its_width) << std::string(field) + " its"
                << col << std::setw(value_width) << std::string(field) + " res"
                << col << std::setw(value_width) << std::string(field) + " inc";
    for (const char *const name : {"Res", "Inc"})
      {
        m_logfile << gap;
        for (const char *const field : {"_u", "_d"})
          m_logfile << (field[1] == 'u' ? "" : col) << std::setw(value_width)
                    << std::string(name) + field;
      }
    m_logfile << gap << std::setw(energy_width) << "energy" << std::endl;
    print_conv_rule();
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_row_label(const std::string &label)
  {
    m_logfile << std::string(LogTable::indent, ' ') << std::right
              << std::setw(LogTable::label_width) << label << std::flush;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_newton_columns(const unsigned int its,
                                                const double       residual,
                                                const double       increment)
  {
    using namespace LogTable;
    m_logfile << std::string(group_gap, ' ') << std::right
              << std::setw(its_width) << its << std::scientific
              << std::setprecision(1) << std::string(column_gap, ' ')
              << std::setw(value_width) << residual
              << std::string(column_gap, ' ') << std::setw(value_width)
              << increment << std::flush;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_newton_blank()
  {
    m_logfile << std::string(LogTable::newton_width, ' ') << std::flush;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_staggered_columns(const double residual_u,
                                                   const double residual_d,
                                                   const double increment_u,
                                                   const double increment_d,
                                                   const double energy)
  {
    using namespace LogTable;
    const std::string gap(group_gap, ' '), col(column_gap, ' ');
    m_logfile << std::right << std::scientific << std::setprecision(1) << gap
              << std::setw(value_width) << residual_u << col
              << std::setw(value_width) << residual_d << gap
              << std::setw(value_width) << increment_u << col
              << std::setw(value_width) << increment_d << gap
              << std::setprecision(5) << std::setw(energy_width) << energy
              << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::log_message(const std::string &message)
  {
    m_logfile << std::string(LogTable::indent + LogTable::label_width +
                               LogTable::group_gap,
                             ' ')
              << message << std::endl;
  }

  template <int dim>
  void
  PhaseFieldSplitSolve<dim>::print_parameter_information()
  {
    m_logfile << "Parameters (" << m_parameters.m_parameter_file
              << ", defaults included):" << std::endl
              << m_parameters.m_parameter_echo << std::endl
              << "Derived quantities" << std::endl
              << "  Model" << std::endl;

    const std::string rational_g =
      "(1-d)^p / [(1-d)^p + a1 d + a1 a2 d^2 + a1 a3 d^3]";
    switch (m_parameters.m_phasefield_model)
      {
        case PhasefieldModel::AT2:
          log_key_value("alpha(d)", "d^2");
          log_key_value("g(d)", "(1-d)^2");
          break;
        case PhasefieldModel::AT1:
          log_key_value("alpha(d)", "d");
          log_key_value("g(d)", "(1-d)^2");
          break;
        case PhasefieldModel::AT1_cohesive:
          log_key_value("alpha(d)", "d");
          log_key_value("g(d)",
                        rational_g +
                          " (quasi-linear: p = 1, a2 = a3 = 0; "
                          "quasi-quadratic: p = 2, a2 >= 1, a3 = 0)");
          break;
        case PhasefieldModel::PFCZM:
          log_key_value("alpha(d)", "2 d - d^2");
          log_key_value("g(d)", rational_g);
          break;
      }

    log_key_value("Crack driving force",
                  use_current_crack_driving_force() ?
                    "current psi+ (irreversibility by d >= d_n)" :
                    "history maximum of psi+ (with threshold)");

    if (dim == 2)
      log_key_value("2D case",
                    m_parameters.m_plane_stress ?
                      "plane stress, " +
                        selection_name(m_parameters.m_plane_stress_split) +
                        " split" :
                      std::string("plane strain"));

    log_key_value("d tangent",
                  m_parameters.m_phasefield_tangent ==
                      PhasefieldTangent::exact ?
                    "exact Newton" :
                    "convexified (local Hessian clamped at 0, modified "
                    "Newton)");

    if (surface_traction_active())
      log_key_value(
        "Surface normal traction",
        number_text(m_parameters.m_surface_normal_traction) + " on boundary " +
          std::to_string(m_parameters.m_surface_traction_id) + ", " +
          (m_parameters.m_surface_traction_ramp == LoadRamp::linear ?
             std::string("linear ramp (t / t_end)") :
             std::string("constant")));

    if (m_parameters.m_anderson_depth > 0)
      AssertThrow(m_parameters.m_omega_aa_switch > 0,
                  ExcMessage("Anderson acceleration is activated, the switch "
                             "has to be a positive interger."));
  }

  template class PhaseFieldSplitSolve<2>;
  template class PhaseFieldSplitSolve<3>;
} // namespace PhaseField
