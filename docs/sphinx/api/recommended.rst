Tuning and batch size
=====================

``tune`` searches keyword settings on your circuit, and ``batch_size`` times a decoder to pick a batch size.

Tuning
------

``tune`` tests settings on shots from your circuit and checks the best on new shots:

.. code-block:: python

   import ldpc
   import stim
   from ldpc.recommended import tune

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   result = tune(circuit, seconds=5)
   print(result)
   decoder = ldpc.Vibe(circuit, **result.keywords)

Pass ``decoder=`` to tune a BP class instead of ``Vibe``, and ``vary=`` to search only chosen keywords, such as the
min-sum scaling:

.. code-block:: python

   result = tune(circuit, decoder=ldpc.BpLsdDecoder, seconds=5,
                 vary=["min_sum_normalization"])

See :doc:`Choosing a decoder </guides/choosing>` for its output and search steps.

.. autofunction:: ldpc.recommended.tune

.. autoclass:: ldpc.recommended.Tuned

.. autoclass:: ldpc.recommended.TunedSetting

Batch size
----------

.. code-block:: python

   from ldpc.recommended import batch_size

   best = batch_size(decoder, circuit)
   print(best.shots, best.shots_per_second)

.. autofunction:: ldpc.recommended.batch_size

.. autoclass:: ldpc.recommended.BatchSize

Warnings
--------

.. autoexception:: ldpc.recommended.RefinementWarning
