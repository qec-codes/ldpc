Sector models
=============

``SectorModel`` stores a circuit's two sectors. ``Vibe`` builds it for you. Build one to inspect or reuse the split
(:doc:`Sector passing </guides/sector_passing>`).

Paper: `Delfosse and Tillich <https://arxiv.org/abs/1401.6975>`__. :doc:`All references </references>`.

.. code-block:: python

   import ldpc
   import stim
   from ldpc.sector import SectorModel

   circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
   model = SectorModel.from_circuit(circuit)
   decoder = ldpc.Vibe(model)

.. autoclass:: ldpc.sector.SectorModel()

Finding a split
---------------

.. code-block:: python

   from ldpc.sector import find_partition

   split = find_partition(circuit)
   assert split["found"] and set(split["labels"]) == {0, 1}
   decoder = ldpc.Vibe(circuit, partition=split["labels"])

.. autofunction:: ldpc.sector.find_partition

.. autofunction:: ldpc.sector.split_detectors

Route names
-----------

``details.route`` holds an index into this list for each shot.

.. autodata:: ldpc.sector.SECTOR_ROUTES
