BpOsdDecoder
============

``BpOsdDecoder`` runs BP and :doc:`repairs </guides/repair>` unsolved shots with OSD-0. It uses the
:ref:`single classes <single-classes>` methods. ``osd_invocations`` counts the OSD-0 solves in the last call.

Papers: `BP+OSD <https://doi.org/10.1103/PhysRevResearch.2.043423>`__ and `its first quantum codes <https://doi.org/10.22331/q-2021-11-22-585>`__; the `Vibe decoding paper <https://arxiv.org/abs/2508.15743>`__ for ``refinement``.

.. code-block:: python

   import ldpc
   import stim

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   dets = circuit.compile_detector_sampler(seed=1).sample(10_000)
   decoder = ldpc.BpOsdDecoder(circuit, max_iterations=20)
   predicted = decoder.batch_decode(dets)
   print(predicted.sum(), "flips,", decoder.osd_invocations, "shots repaired")

.. autoclass:: ldpc.BpOsdDecoder(problem, *, channel_probs=None, max_iterations=None, method='full', backend='auto', **options)

.. autoproperty:: ldpc._core._BpOsdDecoderF32.osd_invocations
