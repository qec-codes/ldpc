BpLsdDecoder
============

``BpLsdDecoder`` runs BP and :doc:`repairs </guides/repair>` unsolved shots with LSD-0. It uses the
:ref:`single classes <single-classes>` methods. ``lsd_invocations`` counts the LSD-0 solves in the last call.

Papers: the `LSD paper <https://doi.org/10.1038/s41467-025-63214-7>`__; the `Vibe decoding paper <https://arxiv.org/abs/2508.15743>`__ for ``refinement``.

.. code-block:: python

   import ldpc
   import stim

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   dets = circuit.compile_detector_sampler(seed=1).sample(10_000)
   decoder = ldpc.BpLsdDecoder(circuit, max_iterations=20)
   predicted = decoder.batch_decode(dets)
   print(predicted.sum(), "flips,", decoder.lsd_invocations, "shots repaired")

.. autoclass:: ldpc.BpLsdDecoder(problem, *, channel_probs=None, max_iterations=None, method='full', backend='auto', **options)

.. autoproperty:: ldpc._core._BpLsdDecoderF32.lsd_invocations
