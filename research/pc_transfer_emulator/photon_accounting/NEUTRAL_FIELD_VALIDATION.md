# Neutral-field calibration and validation on Gadi

From the repository root, run the following inside a persistent login session.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_research_gadi.sh all
```

The driver creates pinned Git worktrees, completes or reuses the original two-seed reference campaign, fits the spatial correction on training coevals, and compares three forecasts on the same native inputs. Each forecast receives the photon source, hydrogen capacity and coeval geometry. The additional fit estimates the continuous neutral fraction using the local illumination history and its neighbours. It retains the parent model's predicted unabsorbed inventory. The driver also compares 8, 12 and 16 box lengths for the historical seed at redshift 6.5 using matched 384- and 1536-direction controls. The `all` action adds two finite-pulse transport audits on the historical 8L fields, one for each escape-fraction slope. Their results are written to `pc_sparse_focal_L256/<successor-commit>/summary.json`. Use `run` for the emulator campaign alone.

Inspect progress from a second login session.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_research_gadi.sh status
```

The output directory is printed by the driver. Under the default run root it is `pc_island_front_L256/<parent-commit>/<successor-commit>/`. The signed `summary.json` lists missing fields, failed gates, timing, the rising-minus-falling volume and mass responses, and adjacent-redshift changes. `8L/historical_seed107097_rising_z6.5.json` reports the original island and shell coordinates with the reference and emulator values at each grid cell. Individual path comparisons use `path12_rising.json`, `path16_rising.json` and their falling counterparts. Completion refers to evaluated cases. The scientific decision is recorded separately in `all_measured_requirements_pass`.

The reference solver tracks escaped and pending photons separately. The fast model predicts their sum. A small closure residual and an accurate prediction for that sum are evaluated independently. Stable-island recovery uses the 384- and 1536-direction references, six-connected periodic components above `xHI > 0.9`, and a strict majority-overlap criterion. An opt-in finite-pulse reference is available with `python -m research.pc_transfer_emulator.photon_accounting.island_sparse_pulse_audit --help`.

## Compare photon pulses on the historical coevals

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_extended_gadi.sh run
```

This command reuses the full-history and finite-pulse runs at `b18004fc`. It then runs two diagnostics on both source slopes of seed 107097 at redshift 6.5. Use `status` in place of `run` to locate the outputs.

- The fixed-fluence experiment uses the same number of photons per pulse at every source amplitude. It follows one monotone neutral-atom trajectory and interpolates the field and photon counts between consecutive pulses. It preserves the fitted pivot of 0.87 photons per H and uses 32 pulses per pivot. The reference uses 32 equal pulses at each query's own total yield. These discretizations can give different neutral fields. The output root is `pc_fixed_fluence_focal_L256`.
- The independent dose convergence experiment reuses the 1536-direction, 32-dose reference and compares it with 64 doses on the same field. The extended driver continues to 128 and then 256 doses only for an arm whose preceding change in total unabsorbed photons per H exceeds the larger of `1e-7` and 5% of the finer value. It reports escaped and pending photons separately. The output root is `pc_teacher_dose_convergence_L256`.

The fixed-fluence experiment also accepts native source and capacity arrays directly. See `python -m research.pc_transfer_emulator.photon_accounting.island_monotone_cli --help` for the supplied source multipliers, path lengths, output directory and restart options.
