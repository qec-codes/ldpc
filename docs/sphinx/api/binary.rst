Matrices and codes
==================

Functions for small check matrices, cycles, alist files and binary linear algebra. Pass matrices as NumPy arrays, SciPy
sparse matrices or ``check_matrix`` from :doc:`compile_dem <dem>`. Most functions return SciPy CSR matrices.

.. code-block:: python

   from ldpc import codes, mod2

   checks = codes.hamming_code(3)
   assert checks.shape == (3, 7)
   assert mod2.rank(checks) == 3
   assert codes.compute_code_dimension(checks) == 4

Check matrices
--------------

.. autofunction:: ldpc.codes.hamming_code

.. autofunction:: ldpc.codes.rep_code

.. autofunction:: ldpc.codes.ring_code

.. autofunction:: ldpc.codes.random_binary_code

Code parameters
---------------

.. autofunction:: ldpc.codes.compute_code_dimension

.. autofunction:: ldpc.codes.compute_avg_hamming_weights

Cycles
------

Short cycles in the Tanner graph can slow belief propagation down or mislead it.

.. code-block:: python

   from ldpc import codes

   checks = codes.hamming_code(3)
   assert codes.girth(checks) == 4
   assert codes.count_cycles(checks, 4) == 3

.. autofunction:: ldpc.codes.girth

.. autofunction:: ldpc.codes.count_cycles

Alist files
-----------

.. code-block:: python

   import os
   import tempfile

   from ldpc import codes

   checks = codes.hamming_code(3)
   with tempfile.TemporaryDirectory() as folder:
       path = os.path.join(folder, "hamming.alist")
       codes.save_alist(path, checks)
       assert (codes.load_alist(path) != checks).nnz == 0

.. autofunction:: ldpc.codes.save_alist

.. autofunction:: ldpc.codes.load_alist

Linear algebra over GF(2)
-------------------------

.. code-block:: python

   from ldpc import codes, mod2

   checks = codes.hamming_code(3)
   words = mod2.nullspace(checks)
   assert words.shape == (4, 7) and not mod2.matmul(checks, words.T).any()
   error, solvable = mod2.solve(checks, [1, 0, 1])
   assert solvable and mod2.matmul(checks, error[:, None]).ravel().tolist() == [1, 0, 1]
   assert mod2.estimate_distance(checks) == 3
   x, z = mod2.logicals(checks, checks)
   assert x.shape == (1, 7) and mod2.matmul(x, z.T).tolist() == [[1]]

.. autofunction:: ldpc.mod2.rank

.. autofunction:: ldpc.mod2.pivot_rows

.. autofunction:: ldpc.mod2.row_basis

.. autofunction:: ldpc.mod2.row_complement_basis

.. autofunction:: ldpc.mod2.row_span

.. code-block:: python

   from ldpc import mod2

   span = mod2.row_span([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
   assert span.toarray().tolist() == [[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]]

.. autofunction:: ldpc.mod2.nullspace

.. autofunction:: ldpc.mod2.row_echelon

.. autoclass:: ldpc.mod2.RowEchelon
   :no-members:

.. autofunction:: ldpc.mod2.inverse

.. autofunction:: ldpc.mod2.solve

.. autofunction:: ldpc.mod2.matmul

.. autofunction:: ldpc.mod2.logicals

.. autofunction:: ldpc.mod2.estimate_distance

Prepared matrices
-----------------

.. autoclass:: ldpc.PCM

.. code-block:: python

   from ldpc.utils import colouring

   assert colouring([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]) == ((0, 2), (1,))

.. autofunction:: ldpc.utils.colouring
