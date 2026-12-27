Detector error models
=====================

``compile_dem`` turns a Stim circuit, or its detector error model, into the matrix, probabilities and observables a decoder needs.

.. code-block:: python

   import ldpc
   import stim
   from ldpc.dem import compile_dem

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   problem = compile_dem(circuit)
   checks, observables = problem.dense()
   print(checks.shape, observables.shape, problem.channel_probs.max())

The decoder classes do this for you when you pass a circuit or a model. For large circuits,
``sparse()`` returns both matrices as :class:`ldpc.PCM`, accepted by every decoder and function here.

``iter_mechanisms`` yields errors one at a time without building a matrix:

.. code-block:: python

   from ldpc.dem import iter_mechanisms

   model = circuit.detector_error_model()
   print(max(len(error.detectors) for error in iter_mechanisms(model)))

.. autofunction:: ldpc.dem.compile_dem

.. autoclass:: ldpc.dem.CompiledDem

.. autoclass:: ldpc.dem.DemPolicy

.. autofunction:: ldpc.dem.iter_mechanisms

.. autoclass:: ldpc.dem.Mechanism
