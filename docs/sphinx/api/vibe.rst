Vibe
====

``Vibe`` runs several BP decoders on each shot and combines what they find into one correction. See
:doc:`the guide </guides/vibe>` and the `Vibe decoding paper <https://arxiv.org/abs/2508.15743>`__.
:doc:`References </references>` lists the component papers.

.. code-block:: python

   import ldpc
   import stim

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   sampler = circuit.compile_detector_sampler(seed=1)
   dets, actual = sampler.sample(100_000, separate_observables=True)
   decoder = ldpc.Vibe(circuit)
   predicted = decoder.batch_decode(dets)
   print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")

Every decoder also has the :doc:`shared calls <results>`: ``decode``, ``batch_decode``, ``explain``, ``counters``.

The rest depends on what you passed:

=========================  =========================================================================================================
You passed                 You also get
=========================  =========================================================================================================
Circuit, sector passing    ``pass_plan(path)`` (sectors and limits), ``path_order(path, sector)`` and ``trim()`` to free GPU memory
Matrix, ``method="full"``  ``members``, ``last_selected_member`` (-1 after repair) and ``last_used_lsd`` or ``last_used_osd`` (CPU)
``window=``                ``start_stream(shots)`` to decode :doc:`rounds as they arrive <window>`, and ``diagnostics``
=========================  =========================================================================================================

``Vibe.from_configuration(problem, record)`` rebuilds a saved decoder. Common keywords appear first below and the rest
under *Other Parameters*. :doc:`Options </guides/options>` explains the common keywords.

.. autoclass:: ldpc.Vibe(problem, *, method=None, ensemble_size=None, backend='auto', **keywords)
   :members: from_configuration
