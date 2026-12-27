Schedules
=========

Configure :doc:`BP </guides/bp>` schedules, check-update rules and matrix update orders.

.. code-block:: python

   import ldpc

   H = [[1, 1, 0], [0, 1, 1]]
   decoder = ldpc.BpDecoder(H, channel_probs=0.05, schedule="SerialVerticalBitwise")

The keywords take the names as strings:

=================  ======================================================================================================
Keyword            Values
=================  ======================================================================================================
``schedule=``      ``"SerialHorizontalCheckwise"``, ``"SerialVerticalBitwise"``, ``"SingleScanFlooding"``, ``"Flooding"``
``check_update=``  ``"MinSum"``, ``"ProductSum"``, ``"ProductSumProbabilityRatios"`` (flooding only)
=================  ======================================================================================================

.. autoclass:: ldpc.BpSchedule()
   :no-members:

.. autoclass:: ldpc.BpCheckUpdate()
   :no-members:

Update orders
-------------

``AxisScheduleSpec`` generates update orders, colours a matrix into layers that update together, and saves orders for
that matrix. Pass the ordered layers to ``layers=`` on a BP class:

.. code-block:: python

   from ldpc.schedules import AxisScheduleSpec

   order = AxisScheduleSpec.coloured(H)
   assert AxisScheduleSpec.from_json(H, order.to_json()) == order
   layers = [order.layers[i] for i in order.layer_order]
   decoder = ldpc.BpDecoder(H, channel_probs=0.05, layers=layers)

.. autoclass:: ldpc.schedules.AxisScheduleSpec
