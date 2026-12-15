#include "DirectSolver.h"

#include <deal.II/base/exceptions.h>

#include <umfpack.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace usr_direct_solver
{
  // ------------------------------------------------------------------------
  // SparseLU
  // ------------------------------------------------------------------------

  SparseLU::SparseLU()
    : m_pattern_ready(false)
    , m_n(0)
    , m_nnz(0)
    , m_symbolic(nullptr)
    , m_numeric(nullptr)
    , m_n_factorizations(0)
  {}



  SparseLU::~SparseLU()
  {
    reset();
  }



  void
  SparseLU::reset()
  {
    if (m_numeric != nullptr)
      umfpack_dl_free_numeric(&m_numeric);
    m_numeric = nullptr;

    if (m_symbolic != nullptr)
      umfpack_dl_free_symbolic(&m_symbolic);
    m_symbolic = nullptr;

    m_position.clear();
    m_p.clear();
    m_i.clear();
    m_x.clear();

    m_pattern_ready = false;
    m_n             = 0;
    m_nnz           = 0;
  }



  void
  SparseLU::setup_pattern(const SparseMatrix<double> &matrix)
  {
    AssertThrow(matrix.m() == matrix.n(), ExcNotQuadratic());

    reset();

    m_n   = matrix.m();
    m_nnz = matrix.n_nonzero_elements();

    m_position.assign(m_nnz, -1);
    m_p.assign(m_n + 1, 0);
    m_i.resize(m_nnz);
    m_x.assign(m_nnz, 0.0);

    // deal.II stores the diagonal first in each row; UMFPACK wants sorted
    // indices. Record, for each stored entry k, where its value goes.
    std::size_t                                       k = 0;
    std::vector<std::pair<std::int64_t, std::size_t>> row; // (column, k)
    for (std::int64_t i = 0; i < m_n; ++i)
      {
        row.clear();
        for (auto it = matrix.begin(i); it != matrix.end(i); ++it, ++k)
          row.emplace_back(it->column(), k);
        std::sort(row.begin(), row.end());

        std::int64_t pos = m_p[i];
        for (const auto &[col, kk] : row)
          {
            m_i[pos]       = col;
            m_position[kk] = pos;
            ++pos;
          }
        m_p[i + 1] = pos;
      }
    AssertThrow(k == m_nnz, ExcInternalError());

    m_pattern_ready = true;
  }



  void
  SparseLU::factorize(const SparseMatrix<double> &matrix)
  {
    // the pattern is set up on first use and after reset(); also guard
    // against a forgotten reset() when the size changes
    if (!m_pattern_ready || m_n != static_cast<std::int64_t>(matrix.m()) ||
        m_nnz != matrix.n_nonzero_elements())
      setup_pattern(matrix);

    std::size_t k = 0;
    for (std::int64_t i = 0; i < m_n; ++i)
      for (auto it = matrix.begin(i); it != matrix.end(i); ++it, ++k)
        m_x[m_position[k]] = it->value();

    if (m_numeric != nullptr)
      umfpack_dl_free_numeric(&m_numeric);
    m_numeric = nullptr;

    double control[UMFPACK_CONTROL];
    umfpack_dl_defaults(control);

    // The sorted CSR arrays, read as CSC, describe the transpose of the
    // matrix; we therefore solve with UMFPACK_At (as deal.II does).
    if (m_symbolic == nullptr)
      {
        const int status = umfpack_dl_symbolic(m_n,
                                               m_n,
                                               m_p.data(),
                                               m_i.data(),
                                               m_x.data(),
                                               &m_symbolic,
                                               control,
                                               nullptr);
        AssertThrow(status == UMFPACK_OK,
                    ExcMessage("umfpack_dl_symbolic failed with status " +
                               std::to_string(status)));
      }

    const int status = umfpack_dl_numeric(m_p.data(),
                                          m_i.data(),
                                          m_x.data(),
                                          m_symbolic,
                                          &m_numeric,
                                          control,
                                          nullptr);
    AssertThrow(status == UMFPACK_OK,
                ExcMessage("umfpack_dl_numeric failed with status " +
                           std::to_string(status)));

    ++m_n_factorizations;
  }



  void
  SparseLU::solve(Vector<double> &x, const Vector<double> &b) const
  {
    AssertThrow(m_numeric != nullptr,
                ExcMessage("SparseLU: solve() called before factorize()."));
    AssertDimension(b.size(), static_cast<std::size_t>(m_n));
    x.reinit(m_n, /*omit_zeroing_entries=*/true);

    double control[UMFPACK_CONTROL];
    umfpack_dl_defaults(control);
    const int status = umfpack_dl_solve(UMFPACK_At,
                                        m_p.data(),
                                        m_i.data(),
                                        m_x.data(),
                                        x.begin(),
                                        b.begin(),
                                        m_numeric,
                                        control,
                                        nullptr);
    AssertThrow(status == UMFPACK_OK,
                ExcMessage("umfpack_dl_solve failed with status " +
                           std::to_string(status)));
  }



  // ------------------------------------------------------------------------
  // SymmetricDirectSolver
  // ------------------------------------------------------------------------

  SymmetricDirectSolver::SymmetricDirectSolver()
    : m_pattern_ready(false)
    , m_n(0)
    , m_nnz(0)
    , m_cholmod_factor(nullptr)
    , m_current(Factorization::none)
    , m_n_cholesky(0)
  {
    cholmod_l_start(&m_cholmod_common);
    // stop the Cholesky factorization as soon as a non-positive pivot is
    // found, since we then fall back to LU anyway
    m_cholmod_common.quick_return_if_not_posdef = 1;
    // do not print: "not positive definite" is expected and handled by the LU
    // fallback, and real errors are reported through AssertThrow on the
    // returned status
    m_cholmod_common.print = 0;
  }



  SymmetricDirectSolver::~SymmetricDirectSolver()
  {
    reset();
    cholmod_l_finish(&m_cholmod_common);
  }



  void
  SymmetricDirectSolver::reset()
  {
    if (m_cholmod_factor != nullptr)
      cholmod_l_free_factor(&m_cholmod_factor, &m_cholmod_common);
    m_cholmod_factor = nullptr;

    m_lu.reset();

    m_lower_position.clear();
    m_lower_p.clear();
    m_lower_i.clear();
    m_lower_x.clear();

    m_pattern_ready = false;
    m_n             = 0;
    m_nnz           = 0;
    m_current       = Factorization::none;
  }



  void
  SymmetricDirectSolver::setup_pattern(const SparseMatrix<double> &matrix)
  {
    AssertThrow(matrix.m() == matrix.n(), ExcNotQuadratic());

    reset();

    m_n   = matrix.m();
    m_nnz = matrix.n_nonzero_elements();

    m_lower_position.assign(m_nnz, -1);
    m_lower_p.assign(m_n + 1, 0);
    m_lower_i.reserve(m_nnz / 2 + m_n);

    // deal.II stores the diagonal first in each row; CHOLMOD wants sorted
    // row indices. Record, for each stored entry k in the lower triangle,
    // where its value goes.
    std::size_t                                       k = 0;
    std::vector<std::pair<std::int64_t, std::size_t>> row; // (column, k)
    for (std::int64_t i = 0; i < m_n; ++i)
      {
        row.clear();
        for (auto it = matrix.begin(i); it != matrix.end(i); ++it, ++k)
          row.emplace_back(it->column(), k);
        std::sort(row.begin(), row.end());

        // lower triangle in CSC: column i holds the rows c >= i, which for a
        // symmetric matrix are the entries c >= i of CSR row i
        for (const auto &[col, kk] : row)
          if (col >= i)
            {
              m_lower_position[kk] = m_lower_i.size();
              m_lower_i.push_back(col);
            }
        m_lower_p[i + 1] = m_lower_i.size();
      }
    AssertThrow(k == m_nnz, ExcInternalError());
    m_lower_x.assign(m_lower_i.size(), 0.0);

    m_cholmod_matrix.nrow   = m_n;
    m_cholmod_matrix.ncol   = m_n;
    m_cholmod_matrix.nzmax  = m_lower_i.size();
    m_cholmod_matrix.p      = m_lower_p.data();
    m_cholmod_matrix.i      = m_lower_i.data();
    m_cholmod_matrix.nz     = nullptr;
    m_cholmod_matrix.x      = m_lower_x.data();
    m_cholmod_matrix.z      = nullptr;
    m_cholmod_matrix.stype  = -1; // symmetric, lower triangle stored
    m_cholmod_matrix.itype  = CHOLMOD_LONG;
    m_cholmod_matrix.xtype  = CHOLMOD_REAL;
    m_cholmod_matrix.dtype  = CHOLMOD_DOUBLE;
    m_cholmod_matrix.sorted = 1;
    m_cholmod_matrix.packed = 1;

    // fill-reducing ordering and symbolic factorization: once per pattern
    m_cholmod_factor = cholmod_l_analyze(&m_cholmod_matrix, &m_cholmod_common);
    AssertThrow(m_cholmod_factor != nullptr &&
                  m_cholmod_common.status == CHOLMOD_OK,
                ExcMessage("cholmod_l_analyze failed with status " +
                           std::to_string(m_cholmod_common.status)));

    m_pattern_ready = true;
  }



  void
  SymmetricDirectSolver::fill_values(const SparseMatrix<double> &matrix)
  {
    std::size_t k = 0;
    for (std::int64_t i = 0; i < m_n; ++i)
      for (auto it = matrix.begin(i); it != matrix.end(i); ++it, ++k)
        if (m_lower_position[k] >= 0)
          m_lower_x[m_lower_position[k]] = it->value();
  }



  void
  SymmetricDirectSolver::factorize(const SparseMatrix<double> &matrix)
  {
    // the pattern is set up on first use and after reset(); also guard
    // against a forgotten reset() when the size changes
    if (!m_pattern_ready || m_n != static_cast<std::int64_t>(matrix.m()) ||
        m_nnz != matrix.n_nonzero_elements())
      setup_pattern(matrix);

#ifdef DEBUG
    // CHOLMOD only reads the lower triangle: the matrix must be symmetric
    {
      double max_abs = 0.0, max_asym = 0.0;
      for (std::int64_t i = 0; i < m_n; ++i)
        for (auto it = matrix.begin(i); it != matrix.end(i); ++it)
          {
            max_abs = std::max(max_abs, std::abs(it->value()));
            max_asym =
              std::max(max_asym,
                       std::abs(it->value() - matrix.el(it->column(), i)));
          }
      Assert(max_asym <= 1.0e-12 * max_abs,
             ExcMessage("SymmetricDirectSolver: matrix is not symmetric."));
    }
#endif

    fill_values(matrix);

    // first try Cholesky; the ordering from cholmod_l_analyze is reused
    cholmod_l_factorize(&m_cholmod_matrix, m_cholmod_factor, &m_cholmod_common);

    // CHOLMOD_OK, CHOLMOD_NOT_POSDEF, or a warning such as CHOLMOD_DSMALL
    // (tiny diagonal); negative values are errors
    AssertThrow(m_cholmod_common.status >= CHOLMOD_OK,
                ExcMessage("cholmod_l_factorize failed with status " +
                           std::to_string(m_cholmod_common.status)));

    if (m_cholmod_common.status == CHOLMOD_NOT_POSDEF ||
        !cholmod_factor_is_positive_definite())
      {
        // not positive definite: fall back to LU (with pivoting); its
        // symbolic analysis is also reused while the pattern is unchanged
        m_lu.factorize(matrix);
        m_current = Factorization::lu;
      }
    else
      {
        m_current = Factorization::cholesky;
        ++m_n_cholesky;
      }
  }



  bool
  SymmetricDirectSolver::cholmod_factor_is_positive_definite() const
  {
    // A supernodal or simplicial LL' factorization only succeeds for a
    // positive definite matrix. A simplicial LDL' factorization (CHOLMOD's
    // choice for small or narrow-band matrices) also succeeds for some
    // indefinite and for negative definite matrices, since it does not
    // require positive pivots; without pivoting it is then not guaranteed to
    // be stable. So we require all pivots D(j) > 0.
    const cholmod_factor *L = m_cholmod_factor;
    if (L->is_super || L->is_ll)
      return true;

    // simplicial LDL': D(j) is stored as the first entry of column j of L
    const std::int64_t *Lp = static_cast<const std::int64_t *>(L->p);
    const double       *Lx = static_cast<const double *>(L->x);
    for (std::int64_t j = 0; j < m_n; ++j)
      if (!(Lx[Lp[j]] > 0.0))
        return false;
    return true;
  }



  void
  SymmetricDirectSolver::solve(Vector<double> &x, const Vector<double> &b)
  {
    AssertThrow(m_current != Factorization::none,
                ExcMessage("SymmetricDirectSolver: solve() called before "
                           "factorize()."));
    AssertDimension(b.size(), static_cast<std::size_t>(m_n));

    if (m_current == Factorization::lu)
      {
        m_lu.solve(x, b);
        return;
      }

    x.reinit(m_n, /*omit_zeroing_entries=*/true);

    cholmod_dense rhs;
    rhs.nrow  = m_n;
    rhs.ncol  = 1;
    rhs.nzmax = m_n;
    rhs.d     = m_n;
    rhs.x     = const_cast<double *>(b.begin());
    rhs.z     = nullptr;
    rhs.xtype = CHOLMOD_REAL;
    rhs.dtype = CHOLMOD_DOUBLE;

    cholmod_dense *solution =
      cholmod_l_solve(CHOLMOD_A, m_cholmod_factor, &rhs, &m_cholmod_common);
    AssertThrow(solution != nullptr,
                ExcMessage("cholmod_l_solve failed with status " +
                           std::to_string(m_cholmod_common.status)));
    const double *values = static_cast<double *>(solution->x);
    std::copy(values, values + m_n, x.begin());
    cholmod_l_free_dense(&solution, &m_cholmod_common);
  }
} // namespace usr_direct_solver
