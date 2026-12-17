# NASA C-MAPSS FD001 Benchmark Dataset Attribution

## Dataset Identity
- **Dataset:** NASA Turbofan Engine Degradation Simulation Data Set (`C-MAPSS`, Subset `FD001`)
- **Maintainer / Source:** NASA Ames Prognostics Center of Excellence (PCoE) / NASA Open Data Portal
- **Reference Citation:** A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO, October 2008.
- **Usage Rights:** Public U.S. Government / NASA Ames Prognostics Data Repository research benchmark (no commercial warranty; citation required).

## Verified FD001 Contents & Cross-Platform Canonical (LF) SHA-256 Digests
- `train_FD001.txt`: `20,631` cycle rows across `100` run-to-failure turbofan units (`26` space-separated numeric columns)
  - Canonical LF SHA-256: `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`
- `test_FD001.txt`: `13,096` truncated pre-failure cycle rows across `100` test units (`26` space-separated numeric columns)
  - Canonical LF SHA-256: `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851`
- `RUL_FD001.txt`: `100` true remaining useful life cycle targets at end of each `test_FD001` trajectory
  - Canonical LF SHA-256: `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca`
- `readme.txt`: Official NASA C-MAPSS readme (`45` lines)
  - Canonical LF SHA-256: `4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b`

## Domain & Generalization Limitations
- `FD001` models **one operating condition (Sea Level)** and **one fault mode (High-Pressure Compressor degradation)**.
- C-MAPSS channels (`21` simulated engine sensors + `3` operational settings) are kept strictly separated from this application's 6-channel industrial machine schema.
- RUL estimates depend on C-MAPSS training assumptions (including piecewise linear RUL cap) and **cannot** be transferred directly to arbitrary industrial motors or pumps without asset-specific run-to-failure validation.
