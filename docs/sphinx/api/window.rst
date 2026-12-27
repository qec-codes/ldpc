Windows and streams (WIP)
=========================

Setting ``window=`` and ``commit=`` on ``Vibe`` or a single class builds a window decoder. ``batch_decode`` decodes all
windows of all shots. See :doc:`Sliding windows </guides/windows>`.

.. code-block:: python

   import ldpc
   import stim

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=12,
                                    after_clifford_depolarization=0.001)
   dets = circuit.compile_detector_sampler(seed=1).sample(100)
   windowed = ldpc.Vibe(circuit, window=5, commit=3)
   predicted = windowed.batch_decode(dets)

Each window uses the chosen class (for example ``ldpc.BpLsdDecoder(circuit, window=5, commit=3)``).
``SlidingWindowDecoder`` takes a function that builds a decoder per window.

Every decoder also has the :doc:`shared calls <results>`: ``decode``, ``batch_decode``, ``explain``, ``counters``.

Streams
-------

A stream decodes detectors that arrive while the experiment runs:

.. code-block:: python

   with windowed.start_stream(len(dets)) as stream:
       while stream.next_round is not None:
           for commit in stream.push(dets[:, stream.next_rows]):
               print(commit["window"], commit["logical_delta"].shape)
       streamed, satisfied = stream.finish()

=================================  ====================================================================
Call                               Gives
=================================  ====================================================================
``start_stream(shots)``            Open a stream (automatic CPU limit starts at 1,024 shots)
``next_round``, ``next_rows``      Next round index (``None`` when done) and its detectors
``push(rows)``                     Push a round and return newly decoded window results
``finish()``                       Return final predictions and convergence flags
=================================  ====================================================================

``push_round``, ``decode_ready`` and ``pop_committed`` run each step of ``push``. Calling ``batch_decode`` while a stream is
open raises an error.

Reference
---------

.. autoclass:: ldpc.window.WindowStream

``Vibe(circuit, window=...)`` and the single classes return their own window decoder, with the calls above, ``trim`` and the
updates of probabilities. The other attributes below belong to ``SlidingWindowDecoder``. For the other window decoders,
``explain()`` and ``diagnostics["native"]`` give these values.

.. autoclass:: ldpc.window.SlidingWindowDecoder

.. autofunction:: ldpc.window.detector_rounds_from_coordinates
