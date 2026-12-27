Protographs
===========

A protograph is a small matrix whose entries represent sums of cyclic shifts. Lifting it by L replaces each entry with
an L x L binary matrix to form the check matrix of a quasi-cyclic code.

.. code-block:: python

   from ldpc import codes
   from ldpc import protograph as pt

   proto = pt.array([[(0,), (0,), (0,)],
                     [(0,), (1,), (3,)]])
   checks = proto.to_binary(7)
   assert checks.shape == (14, 21)
   assert codes.girth(checks) == 12

Write each entry as a tuple of shifts. ``(0, 1)`` is the identity plus a shift by one, and ``()`` is zero.

.. autoclass:: ldpc.protograph.array
   :no-inherited-members:
   :members: T, copy, to_binary

.. autoclass:: ldpc.protograph.RingOfCirculantsF2
   :members: T, len, to_binary

.. autofunction:: ldpc.protograph.identity

.. autofunction:: ldpc.protograph.zeros

.. autofunction:: ldpc.protograph.hstack

.. autofunction:: ldpc.protograph.vstack

.. autofunction:: ldpc.protograph.permutation_matrix
