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
