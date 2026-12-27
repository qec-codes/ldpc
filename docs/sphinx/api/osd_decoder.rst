OsdDecoder
==========

``OsdDecoder`` runs only OSD-0 on :ref:`reliabilities that you supply <own-reliabilities>` for each shot.

Papers: `OSD <https://doi.org/10.1109/18.412683>`__ and `BP+OSD <https://doi.org/10.1103/PhysRevResearch.2.043423>`__; the `Vibe decoding paper <https://arxiv.org/abs/2508.15743>`__ for ``refinement``.

.. code-block:: python

   import ldpc

   H = [[1, 1, 0], [0, 1, 1]]
   decoder = ldpc.OsdDecoder(H, channel_probs=0.05)
   print(decoder.decode([1, 0], llrs=[2.0, 0.1, 3.0]))

.. autoclass:: ldpc.OsdDecoder(problem, *, channel_probs=None, backend='auto', **options)
