#ifndef usrcodes_direct_solver_h
#define usrcodes_direct_solver_h

#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <cholmod.h>

#include <cstdint>
#include <vector>

namespace usr_direct_solver
{
  using namespace dealii;

  // Sparse LU solver (UMFPACK) for general square matrices that are
  // refactorized many times with the same sparsity pattern.
  //
  // Unlike dealii::SparseDirectUMFPACK, which redoes the symbolic analysis
  // (fill-reducing column ordering) in every factorization, the symbolic
  // analysis is computed only once per sparsity pattern; each factorize()
  // only does the numeric factorization.
  //
  // Call reset() whenever the sparsity pattern changes (setup_system, mesh
  // refinement). factorize() only detects a change of the size or of the
  // number of nonzeros; a different pattern with the same size and number of
  // nonzeros is not detected and gives wrong solutions.
  class SparseLU
  {
  public:
    SparseLU();
    ~SparseLU();

    SparseLU(const SparseLU &) = delete;
    SparseLU &
    operator=(const SparseLU &) = delete;

    // Discard all pattern-dependent data (ordering, factorization).
    void
    reset();

    // Numeric LU factorization of the matrix (symbolic analysis on first use
    // after reset() or when the size changes).
    void
    factorize(const SparseMatrix<double> &matrix);

    // Solve A x = b with the most recent factorization.
    void
    solve(Vector<double> &x, const Vector<double> &b) const;

    // number of factorizations since construction
    unsigned int
    n_factorizations() const
    {
      return m_n_factorizations;
    }

  private:
    void
    setup_pattern(const SparseMatrix<double> &matrix);

    bool         m_pattern_ready;
    std::int64_t m_n;
    std::size_t  m_nnz;

    // For each stored matrix entry (in deal.II storage order), its position
    // in the sorted CSR arrays.
    std::vector<std::int64_t> m_position;

    // matrix in CSR format with sorted column indices
    std::vector<std::int64_t> m_p;
    std::vector<std::int64_t> m_i;
    std::vector<double>       m_x;

    void *m_symbolic;
    void *m_numeric;

    unsigned int m_n_factorizations;
  };



  // Sparse direct solver for symmetric matrices that are refactorized many
  // times with the same sparsity pattern (Newton iterations within the
  // staggered scheme).
  //
  // - Tries a sparse Cholesky factorization (CHOLMOD) first. The fill-reducing
  //   ordering (cholmod_analyze) is computed only once per sparsity pattern.
  // - If the matrix turns out not to be positive definite (possible for the
  //   phase-field tangent of non-convex models), it falls back to a sparse LU
  //   factorization (SparseLU, UMFPACK) for that factorization.
  //
  // The matrix must be symmetric: CHOLMOD only reads its lower triangle.
  // Call reset() whenever the sparsity pattern changes (setup_system, mesh
  // refinement); as for SparseLU, factorize() only detects a change of the
  // size or of the number of nonzeros.
  class SymmetricDirectSolver
  {
  public:
    SymmetricDirectSolver();
    ~SymmetricDirectSolver();

    SymmetricDirectSolver(const SymmetricDirectSolver &) = delete;
    SymmetricDirectSolver &
    operator=(const SymmetricDirectSolver &) = delete;

    // Discard all pattern-dependent data (orderings, factorizations).
    void
    reset();

    // Factorize the matrix (Cholesky, or LU if not positive definite).
    void
    factorize(const SparseMatrix<double> &matrix);

    // Solve A x = b with the most recent factorization.
    void
    solve(Vector<double> &x, const Vector<double> &b);

    // Statistics since construction
    unsigned int
    n_cholesky_factorizations() const
    {
      return m_n_cholesky;
    }

    unsigned int
    n_lu_factorizations() const
    {
      return m_lu.n_factorizations() + m_n_lu_restored;
    }

    // Continue the statistics of an earlier run (restart from a checkpoint)
    void
    add_restored_factorization_counts(const unsigned int n_cholesky,
                                      const unsigned int n_lu)
    {
      m_n_cholesky += n_cholesky;
      m_n_lu_restored += n_lu;
    }

  private:
    void
    setup_pattern(const SparseMatrix<double> &matrix);

    void
    fill_values(const SparseMatrix<double> &matrix);

    // true if the current CHOLMOD factorization shows that the matrix is
    // positive definite (all pivots positive)
    bool
    cholmod_factor_is_positive_definite() const;

    // pattern information
    bool         m_pattern_ready;
    std::int64_t m_n;
    std::size_t  m_nnz;

    // For each stored matrix entry (in deal.II storage order), the position
    // in the lower-triangle CSC arrays, or -1 if it is in the strict upper
    // triangle.
    std::vector<std::int64_t> m_lower_position;

    // lower triangle in CSC format (for CHOLMOD)
    std::vector<std::int64_t> m_lower_p;
    std::vector<std::int64_t> m_lower_i;
    std::vector<double>       m_lower_x;

    // CHOLMOD data
    cholmod_common  m_cholmod_common;
    cholmod_sparse  m_cholmod_matrix;
    cholmod_factor *m_cholmod_factor;

    // LU fallback
    SparseLU m_lu;

    // which factorization is current
    enum class Factorization
    {
      none,
      cholesky,
      lu
    };
    Factorization m_current;

    unsigned int m_n_cholesky;
    // LU factorizations of an earlier run (restart), m_lu counts its own
    unsigned int m_n_lu_restored = 0;
  };
} // namespace usr_direct_solver

#endif
