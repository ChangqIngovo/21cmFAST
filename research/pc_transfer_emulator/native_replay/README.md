# Native fields for correction tests

The public replay command runs one stock 21cmFAST initial condition, followed by independent native coevals with the archived L-INTEGRAL template. The ES solver, density evolution and source populations come from 21cmFAST. All redshifts of the same realization share initial conditions. The default geometry is a 256 cMpc box with a 128³ ionization grid and a 384³ initial-density grid. Input generation uses one native thread to preserve the original RNG stream. Each output contains native ES neutral fraction `x`, cumulative native `n_ion` in `s` and evolved atom capacity `1 + density` in `c`. The PC teacher is generated and evaluated separately.

Run these commands from the repository root in the existing campaign’s 21cmFAST environment.

```bash
python -m research.pc_transfer_emulator.native_replay.replay \
    --seed 88231 --redshifts 6.25 --output native/88231
python -m research.pc_transfer_emulator.native_replay.verify \
    native/88231 research/pc_transfer_emulator/native_replay/development_88231.json
```

Omit `--redshifts` to generate the 48 evaluation epochs from 20 to 3. Use a separate output directory per geometry and seed. Checkpoints record the input geometry, template, native runtime, initial-condition hash, three array hashes and archive hash. The template is pinned by its original SHA-256.

For the seven archived 32³ controls, run

```bash
python -m research.pc_transfer_emulator.native_replay.replay \
    --seed 2821 --dimension 32 --hires 96 --redshifts 10 9 8 7.5 7 6.5 6 \
    --output native/control2821
python -m research.pc_transfer_emulator.native_replay.verify \
    native/control2821 research/pc_transfer_emulator/native_replay/control_2821.json
```

The development machine called the same native C routines directly through CFFI, using sources from commit `5d29a9c2220da47a17769b59ff619d6e5ca52bfe`, the template in this directory, FFTW and GSL. Locally reproduced fields were compared cell by cell with the archived controls at all seven redshifts of seeds 2821 and 2822 (42 field arrays). Repeat the control command with seed 2822 and `control_2822.json` to check the second realization. The public command above calls the high-level coeval API used by the production campaign. The development-seed digests fingerprint the local N128 input, while the control digests were measured independently from the original archived inputs.

The published high-resolution native history for seed 95417 supplies an independent cross-platform check. This comparison uses volume- and mass-weighted neutral fractions with an absolute tolerance of `1e-7`. It measures agreement of two global observables; spatial identity requires the separate array-digest comparison. Small floating-point changes between native binaries can change an array digest.

```bash
python -m research.pc_transfer_emulator.native_replay.replay \
    --seed 95417 --redshifts 7.5 6.5 --output native/95417
python -m research.pc_transfer_emulator.native_replay.verify \
    native/95417 research/pc_transfer_emulator/native_replay/gadi_95417.json
```
