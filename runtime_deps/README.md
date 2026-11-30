# H2 runtime snapshot

This directory contains the H2 task, network implementations, robot geometry and calibration used for training and evaluation. The teacher and motion packs are listed in the [transfer manifest](../portable/SHA256SUMS).

The `mjlab_core` directory contains the actual installed MJLab 1.2.0 package from AMP_mjlab, its distribution metadata and its license. This includes the local lab_api additions. The launcher imports this copy. The relocatable environment contains the installed libraries, including MuJoCo, MuJoCo Warp and Torch. The H2 standalone task uses the SuperMimic modules and the pinned Unitree model under `rl_training/mjlab`.

[System requirements and reproduction commands](../docs/REPRODUCTION_ZH.md)
