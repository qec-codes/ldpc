References
==========

.. _refs-citing-ldpc:

Citing ldpc
-----------

If you use ``ldpc`` in your research, please cite the paper of each method you use:

* **Vibe, and refinement of LSD or OSD:**
  `Colour codes reach surface code performance using Vibe decoding <https://arxiv.org/abs/2508.15743>`__.
* **LSD:**
  `Localized statistics decoding for quantum low-density parity-check codes
  <https://doi.org/10.1038/s41467-025-63214-7>`__.
* **BP and BP+OSD:**
  `Decoding across the quantum low-density parity-check code landscape
  <https://doi.org/10.1103/PhysRevResearch.2.043423>`__.

.. code-block:: bibtex

   @misc{koutsioumpas2025vibe,
     title         = {Colour codes reach surface code performance using Vibe decoding},
     author        = {Koutsioumpas, Stergios and Noszko, Tamas and Sayginel, Hasan and
                     Webster, Mark and Roffe, Joschka},
     year          = {2025},
     eprint        = {2508.15743},
     archivePrefix = {arXiv},
     primaryClass  = {quant-ph},
     doi           = {10.48550/arXiv.2508.15743}
   }

   @article{hillmann2025localized,
     title   = {Localized statistics decoding for quantum low-density parity-check codes},
     author  = {Hillmann, Timo and Berent, Lucas and Quintavalle, Armanda O. and
               Eisert, Jens and Wille, Robert and Roffe, Joschka},
     journal = {Nature Communications},
     volume  = {16},
     pages   = {8214},
     year    = {2025},
     doi     = {10.1038/s41467-025-63214-7}
   }

   @article{roffe2020decoding,
     title   = {Decoding across the quantum low-density parity-check code landscape},
     author  = {Roffe, Joschka and White, David R. and Burton, Simon and Campbell, Earl},
     journal = {Physical Review Research},
     volume  = {2},
     number  = {4},
     pages   = {043423},
     year    = {2020},
     doi     = {10.1103/PhysRevResearch.2.043423}
   }

The Vibe decoding paper also covers ``refinement=`` on LSD and OSD. Two methods have an additional paper to cite:

* BP+OSD on quantum codes:
  `Degenerate quantum LDPC codes with good finite length performance <https://doi.org/10.22331/q-2021-11-22-585>`__.
* Sector passing:
  `A decoding algorithm for CSS codes using the X/Z correlations <https://arxiv.org/abs/1401.6975>`__.

The rest of this page is for further reading.

.. _refs-ensembles:

Ensembles
---------

* S. Koutsioumpas, T. Noszko, H. Sayginel, M. Webster and J. Roffe,
  `Colour codes reach surface code performance using Vibe decoding <https://arxiv.org/abs/2508.15743>`_ (2025).
* F. Krieg, P. Bezner and S. ten Brink,
  `SECS: a soft ensemble-combining stage for low-latency decoding <https://arxiv.org/abs/2608.09563>`_ (2026).

.. _refs-sector-passing:

Sector passing
--------------

* N. Delfosse and J.-P. Tillich,
  `A decoding algorithm for CSS codes using the X/Z correlations <https://arxiv.org/abs/1401.6975>`_ (2014).
* A. G. Fowler,
  `Optimal complexity correction of correlated errors in the surface code <https://arxiv.org/abs/1310.0863>`_ (2013).
* A. Paler and A. G. Fowler,
  `Pipelined correlated minimum weight perfect matching of the surface code
  <https://doi.org/10.22331/q-2023-12-12-1205>`_ (2023).
* L. A. Beni, O. Higgott and N. Shutty,
  `Tesseract: a search-based decoder for quantum error correction <https://arxiv.org/abs/2503.10988>`_ (2025), and the
  two-pass decoder of `tesseract-decoder <https://github.com/quantumlib/tesseract-decoder>`_.
* Y. Zhang, R. Li and K. Liu,
  `Fast and accurate correlated decoding of quantum error-correcting codes <https://arxiv.org/abs/2612.01694>`_ (2026),
  and its code, `BSD <https://github.com/inmzhang/bsd-paper>`_.

.. _refs-repair:

Repair
------

* J. Roffe, D. R. White, S. Burton and E. Campbell,
  `Decoding across the quantum low-density parity-check code landscape
  <https://doi.org/10.1103/PhysRevResearch.2.043423>`_ (2020).
* P. Panteleev and G. Kalachev,
  `Degenerate quantum LDPC codes with good finite length performance
  <https://doi.org/10.22331/q-2021-11-22-585>`_ (2021).
* T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille and J. Roffe,
  `Localized statistics decoding for quantum low-density parity-check codes
  <https://doi.org/10.1038/s41467-025-63214-7>`_ (2025).
* M. P. C. Fossorier and S. Lin,
  `Soft-decision decoding of linear block codes based on ordered statistics
  <https://doi.org/10.1109/18.412683>`_ (1995).

.. _refs-belief-propagation:

Belief propagation
------------------

* \R. G. Gallager, `Low-density parity-check codes <https://doi.org/10.1109/TIT.1962.1057683>`_ (1962).
* F. R. Kschischang, B. J. Frey and H.-A. Loeliger,
  `Factor graphs and the sum-product algorithm <https://doi.org/10.1109/18.910572>`_ (2001).
* M. P. C. Fossorier, M. Mihaljević and H. Imai,
  `Reduced complexity iterative decoding of low-density parity check codes based on belief propagation
  <https://doi.org/10.1109/26.768759>`_ (1999), on min-sum.
* J. Chen, A. Dholakia, E. Eleftheriou, M. P. C. Fossorier and X.-Y. Hu,
  `Reduced-complexity decoding of LDPC codes <https://doi.org/10.1109/TCOMM.2005.852852>`_ (2005), on scaled and offset
  min-sum.
* A. Cassagne et al., `AFF3CT: a fast forward error correction toolbox!
  <https://doi.org/10.1016/j.softx.2019.100345>`_ (2019), on the update of a row's
  two minima in the min-sum kernels.
* D. E. Hocevar,
  `A reduced complexity decoder architecture via layered decoding of LDPC codes
  <https://doi.org/10.1109/SIPS.2004.1363033>`_ (2004), on the horizontal schedule.
* J. Zhang and M. P. C. Fossorier,
  `Shuffled iterative decoding <https://doi.org/10.1109/TCOMM.2004.841982>`_ (2005), on the vertical schedule.
* J. Du Crest, F. Garcia-Herrero, M. Mhalla, V. Savin and J. Valls,
  `Layered decoding of quantum LDPC codes <https://arxiv.org/abs/2308.13377>`_ (2023).

.. _refs-circuits-and-windows:

Circuits and windows
--------------------

* C. Gidney, `Stim: a fast stabilizer circuit simulator <https://doi.org/10.22331/q-2021-07-06-497>`_ (2021), and its
  sampling tool `Sinter <https://github.com/quantumlib/Stim/tree/main/glue/sample>`_.
* E. Dennis, A. Kitaev, A. Landahl and J. Preskill,
  `Topological quantum memory <https://doi.org/10.1063/1.1499754>`_ (2002), on overlapping windows.
* A. Gong, S. Cammerer and J. M. Renes,
  `Toward low-latency iterative decoding of QLDPC codes under circuit-level noise
  <https://arxiv.org/abs/2403.18901>`_ (2024).

.. _refs-benchmark-decoders:

Other decoders in the benchmarks
--------------------------------

See :ref:`Sector passing <refs-sector-passing>` for the tesseract and BSD papers, and
:ref:`Circuits and windows <refs-circuits-and-windows>` for guided decimation.

* O. Higgott and C. Gidney,
  `Sparse Blossom: correcting a million errors per core second with minimum-weight matching
  <https://doi.org/10.22331/q-2025-01-20-1600>`_ (2025), on PyMatching.
* C. Gidney and C. Jones,
  `New circuits and an open source decoder for the color code <https://arxiv.org/abs/2312.08813>`_ (2023), on
  Chromobius.
* T. Müller, T. Alexander, M. E. Beverland, M. Bühler, B. R. Johnson, T. Maurer and D. Vandeth,
  `Improved belief propagation is sufficient for real-time decoding of quantum memory
  <https://arxiv.org/abs/2506.01779>`_ (2025), on Relay-BP.
* M. Ye, D. Wecker and N. Delfosse,
  `Beam search decoder for quantum LDPC codes <https://arxiv.org/abs/2512.07057>`_ (2025).
* M. Ye and N. Delfosse,
  `PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors
  <https://arxiv.org/abs/2611.13373>`_ (2026).
* A. S. Maan, F. Garcia-Herrero, A. Paler and V. Savin,
  `Decoding correlated errors in quantum LDPC codes <https://doi.org/10.1038/s41467-026-70556-3>`_ (2026), on GARI.
* A. Leverrier and R. Urbanke,
  `Approximating optimal decoding of quantum LDPC codes with narrow frontiers <https://arxiv.org/abs/2606.20513>`_
  (2026), on Frontier.
* A. Leverrier,
  `Guided Frontier: Using BP to Guide Dynamic-Programming Decoding of Quantum LDPC Codes
  <https://arxiv.org/abs/2612.15295>`_ (2026).
* A. Bhardwaj, M. Ma, N. Meister, R. King, D. Bluvstein, J. Preskill, M. Cain, Q. Xu and H.-Y. Huang,
  `High-rate qLDPC processors <https://arxiv.org/abs/2607.28795>`_ (2026), on the telescoping decoder.
