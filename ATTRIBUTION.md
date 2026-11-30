# Attribution

This study adapts the model, deterministic training loop, tuning procedure and
Sunbird launchers from `DeepONet_Breeder_Study`, source commit
`83ee88a72c8f1794a91b7f759a0e83a7d3ba379e`.
The copied source-file hashes are recorded in `docs/manual/baseline_origin.json`.

The underlying DeepONet implementation was adapted from
`prajwal1798/Feature_Extraction`, commit `6c0d0e1`, under GPL-3.0.
The original license and source notices are retained. This study is distributed
under the same GPL-3.0 license; see LICENSE.

The smooth-channel convection model follows the Darcy Colebrook relation and
the Gnielinski Nusselt correlation, as specified for this study. It uses the
same calculation approach as the user's Flux Balance Method. Fluid properties
are prescribed constants, with helium bulk temperature fixed at 300 K.

References:

- Lu et al., *Learning nonlinear operators via DeepONet based on the universal
  approximation theorem of operators*, Nature Machine Intelligence (2021).
- Gnielinski, *New equations for heat and mass transfer in turbulent pipe and
  channel flow*, International Chemical Engineering 16 (1976), 359–368.
