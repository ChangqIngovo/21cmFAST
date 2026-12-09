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

## Native-input neural emulator

The fitted emulator predicts continuous neutral fractions from the emitted photon grid `s`, hydrogen capacity grid `c`, redshift, box side in cMpc and maximum path in box lengths. A periodic residual CNN predicts the spatial field. A second head estimates the combined number of escaped and pending photons per hydrogen atom. The output is bounded and adjusted to the predicted mass-weighted neutral fraction. Inference requires only the JSON weights and the native arrays. Angular and finite-pulse transport supply offline training labels and independent validation fields.

To forecast a coeval from a trained checkpoint:

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_distilled_emulator \
    --model emulator.json --input native.npz --output forecast.npz \
    --box-len 256 --redshift 6.5 --periods 8
```

The output NPZ contains `xHI` and a JSON scalar `diagnostics` with the predicted unabsorbed photon inventory, measured mass and volume fractions, and ledger residual. The small-box pilot and Gadi-calibrated weights are distinct models.

The full Gadi comparison with the previous angular-feature emulator uses both source slopes through both 48-redshift histories. Extra training redshifts use an original training seed. The output root defaults to `/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/`. The report records separate errors for spectra, islands, photon inventory, the response to changing source intensity, and the paired rising-minus-falling escape-fraction response.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh run
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh status
```

For an eight-field late-time comparison on an existing reference campaign, use `quick` and `quick-status`. To fit directly from prepared training files, `island_distilled_data` can build and authenticate manifests and `island_distilled_train` exports both heads to a single checkpoint. Additional approximate labels can be supplied for just the spatial head.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_distilled_train \
    --calibration train/manifest.json --field-only pretrain/manifest.json \
    --output emulator.json
```

### Fit the emulator on Gadi

From a persistent Gadi shell run the following to obtain an independently usable model from the four registered training seeds at redshift 6.5.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh train
```

This command reuses matched training inputs and 1536-direction checkpoints case by case. PBS computes missing training labels, fits both heads, writes `train/emulator.json`, and predicts an example on the worker. `train-status` prints the model, original native input and example forecast paths. The default run root is `/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/`. The shell locates the Gadi runtime through the previous training or angular campaign. A standalone installation can set `PC_DISTILLED_RUNTIME` to the native runtime directory containing `runtime.env`, `python_path.txt`, `compiler_path.txt` and `native_source_path.txt`.

To predict another native field on a compute node, supply an NPZ containing `s` and `c` (or `source` and `capacity`). The final three arguments are redshift, box length in cMpc, and propagation length in box periods.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh predict native.npz forecast.npz 6.5 256 8
```

`PC_DISTILLED_MODEL` can point to another fitted checkpoint. The output NPZ contains `xHI` and its photon-budget diagnostics.

### Fit the optional small-island correction

`island_topology_readout` learns a spatial correction on separate calibration seeds while keeping the parent CNN and photon inventory fixed. It uses opposing neighbourhoods and gives small connected neutral components extra training weight. The composite JSON contains both the parent weights and the fitted correction. Calibration seeds must be disjoint from the parent fits. Reserve independent seeds for evaluation.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_topology_readout fit \
    --model emulator.json --calibration extra_train/manifest.json --output composite.json
python3 -m research.pc_transfer_emulator.photon_accounting.island_topology_readout predict \
    --model composite.json --input native.npz --output forecast.npz \
    --box-len 256 --redshift 6.5 --periods 8
```
