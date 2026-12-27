BpDecoder
=========

``BpDecoder`` runs only :doc:`belief propagation </guides/bp>` and uses the :ref:`single classes <single-classes>` interface.

Papers: `Gallager <https://doi.org/10.1109/TIT.1962.1057683>`__ and `Kschischang and others <https://doi.org/10.1109/18.910572>`__.

.. code-block:: python

   import ldpc

   H = [[1, 1, 0], [0, 1, 1]]
   decoder = ldpc.BpDecoder(H, channel_probs=0.05, max_iterations=20)
   print(decoder.decode([1, 0]), decoder.converged)

.. autoclass:: ldpc.BpDecoder(problem, *, channel_probs=None, max_iterations=None, method='full', backend='auto', **options)
