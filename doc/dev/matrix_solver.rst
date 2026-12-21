.. _matrix_solver:

Matrix Solvers
==============

.. _cable_equation:

Cable Equation
--------------

At the heart of the time evolution step in Arbor we find a linear system that must
be solved once per time step. This system arises from the cable equation

.. math::
   C \partial_t V = \frac{\sigma}{2\pi a}\partial_x(a^2\partial_x V) + I

   I: \mbox{External currents}

   V: \mbox{Membrane potential}

   a: \mbox{cable radius}

   \sigma: \mbox{conductivity}

after discretisation into CVs, application of the FVM, and choosing an implicit
Euler time step as

.. math::
   \left(\frac{\sigma_i C_i}{\Delta\,t} + \sum_{\delta(i, j)} a_{ij}\right)V_i^{k+1} - \sum_{\delta(i, j)} a_{ij} V_j^{k+1}
     = \frac{\sigma_i C_i}{\Delta\,t}V_i^k + \sigma_i I_i

where :math:`\delta(i, j)` indicates whether two CVs are adjacent. It is written
in the form of a sparse matrix, symmetric by construction.

The currents :math:`I` originate from the ion channels on the CVs in question,
see the discussion on mechanisms for further details. As :math:`I` potentially
depends on :math:`V`, the cable equation is non-linear. We model these
dependencies up to the first order as :math:`I = gV + J` and collect all higher
orders into :math:`J`. This is done to improve the accuracy and stability of the
solver. Finding :math:`I` requires the computation of the symbolic derivative
:math:`g = \partial_V I` during compilation of the mechanisms. At runtime
:math:`g` is updated alongside the currents :math:`I` using that symbolic
expression.

Each *branch* in the morphology leads to a tri-diagonal block in the matrix
describing the system, since *branches* do not contain interior branching
points. Thus, an interior CV couples to only its neighbours (and itself).
However, at branch points, we need to factor in the branch's parents, which
couple blocks via entries outside the tri-diagonal structure. To ensure
un-problematic data dependencies for the use of a substitution algorithm, i.e., each
row depends only on those of larger indices, we enumerate CVs in breadth-first
ordering. This particular form of matrix is called a *Hines matrix*.

CPU
---

.. note:: See ``arbor/backends/multicore/cable_solver.hpp``:

          * ``struct cable_solver``
            * the ``cable_solver`` constructor sets up the static parts
            * the dynamic part and the solver both live in ``solve``

The matrix solver proceeds in two phases: assembly and the actual solving; on
the CPU the two are fused into a single call (a private ``do_solve`` helper).
Since
we are working on cell groups, not individual cells, this is executed for each
cell's matrix.

Assembly
^^^^^^^^

We store the matrix in compressed form, as its upper and main diagonals. The
static parts -- foremost the main diagonal -- are computed once at construction
time and stored. The dynamic parts of the matrix and the right-hand side of the
equation are recomputed at the start of ``solve``, before any elimination has
touched the diagonals.

Solving
^^^^^^^

The CPU implementation is a straight-forward implementation of a modified
Thomas-algorithm, using an extra input for the parent relationship. If each
parent is simply the previous CV, we recover the Thomas algorithm.

.. code:: c++

  // Solve the systems for all cells of a cell group in one pass; s holds
  // the CV ranges of each cell, so cell idx covers [s[idx], s[idx+1]).
  void do_solve(const arb_index_type* s, int ncells,
                      arb_value_type* rhs,       // rhs / solution
              const arb_value_type* diagonal,    // main diagonal
              const arb_value_type* upper,       // upper diagonal
              const arb_index_type* parents) {   // CV's parent
    // backward substitution
    for (int idx = 0; idx < ncells; ++idx) {
      auto lo = s[idx], hi = s[idx+1];
      for (int i = hi-1; i>lo; --i) {
        const auto parent  = parents[i];
        const auto factor  = upper[i] / diagonal[i];
        diagonal[parent]  -= factor * upper[i];
        rhs[parent]       -= factor * rhs[i];
      }
      // solve root
      rhs[lo] /= diagonal[lo];

      // forward substitution
      for(int i = lo+1; i<hi; ++i) {
        const auto parent = parents[i];
        rhs[i] -= upper[i] * rhs[parent];
        rhs[i] /= diagonal[i];
      }
    }
  }

(The real code performs the same loop nest three times -- assembly of the
diagonal and rhs, then the backward substitution, then the root and forward
substitution -- so that the parts that can run over all cells without
inter-cell dependencies are kept separate.)

GPU
---

.. note:: See ``arbor/backends/gpu/matrix_state_fine.hpp``:

          * ``struct matrix_state_fine``
            * the ``matrix_state_fine`` constructor sets up the static parts
            * the dynamic part is found in ``assemble``
            * the solver lives in ``solve``.

          The kernel launchers themselves are free functions in
          ``arbor/backends/gpu/matrix_fine.hpp``. A simpler solver in
          "flat" matrix layout (``assemble_matrix_flat`` and
          ``solve_matrix_flat`` in ``matrix_assemble.cu`` and
          ``matrix_solve.cu``) is retained in the tree, but currently has
          no callers.

The GPU implementation of the matrix solver is more complex to improve
performance and make reasonable use of the hardware's capabilities.
In particular, it trades a more complex assembly (and structure) for improved
performance.

Looking back at the structure of the Hines matrix, we find that we can solve
blocks in parallel, as long as their parents have been processed. Therefore,
starting at the root, we parallelise over the children of each branching point
and synchronise execution at each such branching point. Each such step is called
a *level*. Execution time is further optimised by packing blocks into threads by
size and splitting overly large blocks to minimise divergence.

A detailed description can be found `here
<https://arxiv.org/ftp/arxiv/papers/1810/1810.12742.pdf>`_ and the references
therein are worthwhile further reading.
