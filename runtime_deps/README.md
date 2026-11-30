# H2 runtime snapshot

The H2 task, networks, robot XML, meshes, teacher, motion packs, alignment and action bounds are copies of the local xee-teleop-rl working tree on 2026-11-30. Its HEAD at capture was `ae2f0404c79a131d97084013dd668c747b780622`. The working-tree files in this project are the runtime sources. The large teacher and NPZ files are identified by content in [the transfer manifest](../portable/SHA256SUMS).

The `mjlab_core` directory contains the actual installed MJLab 1.2.0 package from AMP_mjlab, its distribution metadata and its license. This includes the local lab_api additions. The launcher imports this copy. The relocatable environment contains the installed libraries, including MuJoCo, MuJoCo Warp and Torch. The H2 standalone task uses the SuperMimic modules and the pinned Unitree model under `rl_training/mjlab`.

[System requirements and reproduction commands](../docs/REPRODUCTION_ZH.md)
