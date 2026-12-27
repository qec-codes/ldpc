Shared calls and results
========================

Build a decoder once and use the same methods to decode any number of shots.

.. code-block:: python

   import ldpc

   H = [[1, 1, 0], [0, 1, 1]]
   decoder = ldpc.BpLsdDecoder(H, channel_probs=0.05)
   rows, details = decoder.batch_decode([[1, 0], [0, 1]], details=True)
   print(rows, details.converged)

===========================  =================================================
Call                         Gives
===========================  =================================================
``decode(syndrome)``         Result for one shot
``batch_decode(syndromes)``  Batch results, one row per shot
``decode_correction``        One-shot correction, even with observables
``batch_decode_correction``  Batch corrections, even with observables
``explain(shots)``           Execution plan, except on a GPU matrix
``converged``                True if the last row is known to solve its syndrome
``counters``                 Counters from the last call
``configuration()``          Keywords as JSON-ready data
===========================  =================================================

``decode`` and ``batch_decode`` return logical flips when the decoder has observables, and corrections otherwise.
The signatures below come from ``BpLsdDecoder``, and the last three methods come from sector passing. See
:doc:`Quick start </guides/usage>` for examples.

- The two correction calls take the same arguments as ``decode`` and ``batch_decode``, except ``bit_packed``. For sector
  passing in windows or on CUDA, build ``Vibe`` with ``proof="syndrome"``.
- Every shot gets a row. Unsolved shots have ``converged`` False.
- Read ``converged``, ``iter`` and ``log_prob_ratios`` right after ``decode``. For a batch use ``details=True``.
- Do not change an input array until the call returns.
- ``update_channel_probs`` updates the probabilities of an existing decoder. ``update_llrs`` takes log-likelihood ratios,
  unchecked on the CPU. :doc:`The guide </guides/vibe>` shows both calls.
- Calls on one decoder run one at a time, so use one decoder per thread.

.. _single-classes:

The single classes
------------------

:doc:`BpDecoder <bp_decoder>`, :doc:`BpOsdDecoder <bposd_decoder>`, :doc:`BpLsdDecoder <bplsd_decoder>`,
:doc:`OsdDecoder <osd_decoder>` and :doc:`LsdDecoder <lsd_decoder>` decode your matrix, or the whole matrix of a circuit
or detector error model. ``window=`` makes any of them a :doc:`window decoder <window>`. ``method="sector_passing"``
runs :doc:`one path </guides/sector_passing>` of sector passing with a BP class and returns ``Vibe``'s decoder for it.

Otherwise the three BP classes also have:

===============================  ==========================================================================
Call                             Gives
===============================  ==========================================================================
``iter``                         Iteration count of the last ``decode``
``log_prob_ratios``              Final LLRs of ``decode`` (pass ``collect_posteriors=True`` on CUDA)
``bp_converged``                 On repair decoders, whether BP solved the last ``decode`` without repair
``last_batch_bp_failed_shots``   On repair decoders, count of shots in the last batch that BP failed
===============================  ==========================================================================

.. _own-reliabilities:

Custom reliabilities
--------------------

``OsdDecoder`` and ``LsdDecoder`` do not run BP. You can pass per-shot log-likelihood ratios ``log((1 - p) / p)`` via
``llrs=`` to ``decode`` (shape ``(bit_count,)``) or ``batch_decode`` (shape ``(shots, bit_count)``) to override the
decoder's stored priors. A positive value favours no fault.

Reference
---------

.. automethod:: ldpc._core._BpLsdDecoderF32.decode

.. automethod:: ldpc._core._BpLsdDecoderF32.batch_decode

.. automethod:: ldpc._core._BpLsdDecoderF32.explain

.. autoproperty:: ldpc._core._BpLsdDecoderF32.counters

.. automethod:: ldpc._core._BpLsdDecoderF32.update_llrs

.. autoproperty:: ldpc._core._BpLsdDecoderF32.iter

.. autoproperty:: ldpc._core._BpLsdDecoderF32.log_prob_ratios

.. autoproperty:: ldpc._core._BpLsdDecoderF32.bp_converged

.. autoproperty:: ldpc._core._BpLsdDecoderF32.last_batch_bp_failed_shots

.. automethod:: ldpc.sector._SectorDecoder.configuration

.. automethod:: ldpc.sector._SectorDecoder.update_channel_probs

.. automethod:: ldpc.sector._SectorDecoder.update_llrs

.. autoclass:: ldpc.BatchDetails()
   :no-members:

Arrays already on the GPU
-------------------------

On a CUDA build the single classes and ``Vibe`` on a matrix also have
``batch_decode_device_into(syndromes, output)``. Both must be contiguous ``uint8`` arrays on the decoder's GPU (for example
CuPy), with one row per shot. ``logical=True`` writes predictions. A call accepts at most one chunk.

Sizes
-----

Whole-matrix decoders expose dimensions as ``check_count``, ``bit_count`` and ``logical_count``, and active settings as
attributes such as ``max_iterations``. Sector-passing decoders store sizes on ``model`` and active settings in
``explain()["options"]``. On both, ``configuration()`` returns the keywords you set.
