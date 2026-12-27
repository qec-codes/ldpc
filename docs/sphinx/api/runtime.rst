Warnings and runtime
====================

Query what this build and machine support, and catch decoder warnings.

.. code-block:: python

   import ldpc

   print(ldpc.__version__, ldpc.simd_backend())

.. autofunction:: ldpc.simd_backend

.. autofunction:: ldpc.capabilities

.. autofunction:: ldpc.memory_budget

.. autoexception:: ldpc.QuantizationWarning

.. autoexception:: ldpc.PathOversubscriptionWarning
