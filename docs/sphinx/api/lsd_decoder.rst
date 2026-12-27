LsdDecoder
==========

``LsdDecoder`` runs only LSD-0 on :ref:`reliabilities that you supply <own-reliabilities>` for each shot.

Papers: the `LSD paper <https://doi.org/10.1038/s41467-025-63214-7>`__; the `Vibe decoding paper <https://arxiv.org/abs/2508.15743>`__ for ``refinement``.

.. code-block:: python

   import ldpc

   H = [[1, 1, 0], [0, 1, 1]]
   decoder = ldpc.LsdDecoder(H, channel_probs=0.05)
   print(decoder.decode([1, 0], llrs=[2.0, 0.1, 3.0]))

.. autoclass:: ldpc.LsdDecoder(problem, *, channel_probs=None, backend='auto', **options)
