/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * ---------------------------------------------------------------------
 */

// Output helpers: DataOut with 3 x 3 tensors in 2D and the cell-local L2
// projection onto FE_DGQ (stress output)

#ifndef PHASEFIELD_POSTPROCESSING_H
#define PHASEFIELD_POSTPROCESSING_H

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/full_matrix.h>

#include <deal.II/numerics/data_out.h>

#include <string>
#include <vector>

namespace PhaseField
{
  using namespace dealii;

  // DataOut that also writes 3 x 3 tensors in 2D. DataOut itself groups
  // tensor components in blocks of dim * dim, but the VTU writer takes any
  // range of 9 components as a 3 x 3 tensor. The 9 components are added as
  // scalars named <name>_xx, <name>_xy, ..., <name>_zz (row by row);
  // declare_full_tensor(name) turns them into one tensor <name> in the VTU
  // output (VTU/VTK writers only).
  template <int dim>
  class DataOutWithFullTensors : public DataOut<dim>
  {
  public:
    static std::vector<std::string>
    component_names(const std::string &name)
    {
      std::vector<std::string> names;
      for (const char *const c :
           {"xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"})
        names.push_back(name + "_" + c);
      return names;
    }

    void
    declare_full_tensor(const std::string &name)
    {
      m_full_tensor_names.push_back(name);
    }

    std::vector<
      std::tuple<unsigned int,
                 unsigned int,
                 std::string,
                 DataComponentInterpretation::DataComponentInterpretation>>
    get_nonscalar_data_ranges() const override
    {
      auto ranges = DataOut<dim>::get_nonscalar_data_ranges();
      const std::vector<std::string> names = this->get_dataset_names();
      for (const std::string &tensor_name : m_full_tensor_names)
        {
          const std::vector<std::string> expected =
            component_names(tensor_name);
          const auto first = std::find(names.begin(), names.end(), expected[0]);
          AssertThrow(first != names.end() && names.end() - first >= 9 &&
                        std::equal(expected.begin(), expected.end(), first),
                      ExcMessage("The 9 components of the tensor '" +
                                 tensor_name +
                                 "' have to be added as consecutive scalars."));
          const unsigned int i = first - names.begin();
          ranges.emplace_back(
            i,
            i + 8,
            tensor_name,
            DataComponentInterpretation::component_is_part_of_tensor);
        }
      return ranges;
    }

  private:
    std::vector<std::string> m_full_tensor_names;
  };

  // Cell-local L2 projection of quadrature point values onto FE_DGQ(p).
  // FE_DGQ has no coupling between cells, so the projection is a separate
  // small problem per cell:
  //   M_K c = B_K v,  M_ij = (phi_i, phi_j)_K,  B_iq = phi_i(x_q) JxW_q,
  // with v the values at the quadrature points and c the nodal values.
  // reinit(cell) returns P_K = M_K^{-1} B_K (n_dofs x n_q). The mass matrix
  // uses QGauss(p + 2) as VectorTools::project() does. Used for the stress
  // output.
  template <int dim>
  class CellwiseL2ProjectionDG
  {
  public:
    CellwiseL2ProjectionDG(const unsigned int     poly_degree,
                           const Quadrature<dim> &quadrature)
      : m_fe(poly_degree)
      , m_fe_values_mass(m_fe,
                         QGauss<dim>(poly_degree + 2),
                         update_values | update_JxW_values)
      , m_fe_values_qp(m_fe,
                       quadrature,
                       update_values | update_gradients | update_JxW_values)
      , m_mass(m_fe.n_dofs_per_cell(), m_fe.n_dofs_per_cell())
      , m_mass_inverse(m_fe.n_dofs_per_cell(), m_fe.n_dofs_per_cell())
      , m_rhs_matrix(m_fe.n_dofs_per_cell(), quadrature.size())
      , m_projection(m_fe.n_dofs_per_cell(), quadrature.size())
    {}

    const FullMatrix<double> &
    reinit(const typename Triangulation<dim>::cell_iterator &cell)
    {
      m_fe_values_mass.reinit(cell);
      m_fe_values_qp.reinit(cell);

      const unsigned int n_dofs = m_fe.n_dofs_per_cell();
      m_mass                    = 0.0;
      for (const unsigned int q : m_fe_values_mass.quadrature_point_indices())
        for (unsigned int i = 0; i < n_dofs; ++i)
          for (unsigned int j = 0; j < n_dofs; ++j)
            m_mass(i, j) += m_fe_values_mass.shape_value(i, q) *
                            m_fe_values_mass.shape_value(j, q) *
                            m_fe_values_mass.JxW(q);

      for (const unsigned int q : m_fe_values_qp.quadrature_point_indices())
        for (unsigned int i = 0; i < n_dofs; ++i)
          m_rhs_matrix(i, q) =
            m_fe_values_qp.shape_value(i, q) * m_fe_values_qp.JxW(q);

      m_mass_inverse.invert(m_mass);
      m_mass_inverse.mmult(m_projection, m_rhs_matrix);
      return m_projection;
    }

    const FE_DGQ<dim> &
    get_fe() const
    {
      return m_fe;
    }

    // shape values and gradients at the quadrature points of the last cell
    const FEValues<dim> &
    get_fe_values_qp() const
    {
      return m_fe_values_qp;
    }

  private:
    const FE_DGQ<dim>  m_fe;
    FEValues<dim>      m_fe_values_mass;
    FEValues<dim>      m_fe_values_qp;
    FullMatrix<double> m_mass;
    FullMatrix<double> m_mass_inverse;
    FullMatrix<double> m_rhs_matrix;
    FullMatrix<double> m_projection;
  };
} // namespace PhaseField

#endif // PHASEFIELD_POSTPROCESSING_H
