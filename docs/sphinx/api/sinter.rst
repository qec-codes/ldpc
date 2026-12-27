Sinter
======

``SinterDecoder`` lets Sinter run any decoder class. See :doc:`the guide </guides/sinter>`.

.. code-block:: python

   import ldpc
   from ldpc.sinter_decoder import SinterDecoder, sinter_decoders

   decoders = sinter_decoders(SinterDecoder(ldpc.Vibe))
   print(list(decoders))

====================================  ===========================================
Name                                  Use
====================================  ===========================================
``SinterDecoder(Class, **keywords)``  Wrap a decoder for ``custom_decoders=``
``sinter_decoders(...)``              Dict for ``custom_decoders=``, with aliases
``sinter_decoders()``                 Three default decoders for the Sinter CLI
``SinterSampler(Class)``              Sample and decode on CPU and GPU together
====================================  ===========================================

.. autoclass:: ldpc.sinter_decoder.SinterDecoder
   :members: from_configuration

.. autofunction:: ldpc.sinter_decoder.sinter_decoders

.. autoclass:: ldpc.sinter_decoder.SinterSampler
   :no-members:
