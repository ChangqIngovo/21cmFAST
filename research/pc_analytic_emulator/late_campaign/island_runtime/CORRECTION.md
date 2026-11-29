# Train the photon-conserving correction

The field target is the signed difference between the PC teacher and native ES neutral fractions at the same redshift, initial conditions and grid position. The inference stage uses native fields and a deployable photon budget. One group of comparisons fixes the native-only frozen-v2 budget. A second fits a global budget correction on training seeds to test mass and endpoint errors separately from spatial allocation. The `native_budget_only` control projects native ES onto the same feasible budget and cell bounds. Compare it with the learned correction to isolate the effect of learning where neutral hydrogen is redistributed. The exploratory `amplitude_correction` tests quantile recalibration of the ranked neutral fractions under the frozen budget, using the same training histories.

## Run on Gadi

From the 21cmFAST checkout, submit the 256 cMpc experiment with

```bash
git switch late-neutral-emulator
git pull --ff-only origin late-neutral-emulator
bash research/pc_analytic_emulator/late_campaign/submit_correction.sh
```

The PBS launcher chains history jobs so the campaign uses up to 32 CPUs at a time. The ionization grid is 128³ and the initial density grid is 384³. Each of the six seeds covers the 35 half-redshift snapshots from 20 to 3 and 11 additional redshifts near the end of reionization. Seeds 77011, 77012 and 77013 supply training fields. Evaluation includes the known late failure (77021), a realization used in the earlier validation campaign (88231), and a new held-out realization (88241). The code checks the initial-condition hashes before fitting. The finite PC teacher is run coevally at each redshift. This campaign measures emulator fidelity to that teacher.

The launcher uses the prepared PC runtime (`PC_LATE_PARENT`), the full-history generator (`PC_LATE_SERIES`) and the frozen-v2 release (`PC_LATE_V2`). Their default paths match the preceding Gadi experiments. Completed history segments in `PC_ISLAND_CACHE`, `PC_ISLAND_ROOT` and `PC_CORE_ROOT` are optional. Their redshifts, seed, initial conditions and paired field checksums are verified before reuse. Any missing segments are generated with the prepared solver. Without cached fields the six jobs generate 276 matched epochs. Running the launcher again reuses verified work.

The default result directory is `/g/data/qp00/sz4640/21cmfast_runs/pc_correction_L256_N128_v1/reports`. Set `PC_CORRECTION_ROOT` before submitting to choose a different campaign directory. `rows.csv` contains one row per seed, redshift and method. `summary.json` records field errors, high-neutral-fraction cell recovery, spectral errors and photon-ledger tests. `model.json` holds the trained corrections. Compare `amplitude_correction` and `amplitude_learned_budget` to isolate the effect of changing the total neutral mass under the same amplitude model.

## What the models learn

The direct model learns the signed target `teacher_xHI - native_es_xHI` using three spatial inputs, native ES, source photons and atom capacity. Eight derived predictors feed a fixed tanh basis with 146 fitted readout coefficients. The ridge-regularized squared error weights snapshots equally and corrects for the cell-sampling probabilities. The gain model starts from the frozen ES-to-PC correction and fits 48 coefficients to its remaining signed error. The amplitude model fits a continuous quantile map from frozen to teacher neutral fractions conditional on the predicted global neutral fraction. It uses finer quantiles near both tails and applies the map to each cell. Heterogeneous physical bounds can change the ordering of cells. No model trains a separate threshold classifier.

Each spatial model produces a field subject to the deployment budget and the local upper bound from unavoidable absorption in the source cell. The optional global model learns the late neutral inventory from training realizations and infers an independent unabsorbed photon count before the spatial projection. The reported ledger checks the field against this count. Rows report power for the proxy brightness field `(density / mean_density) * xHI`. The raw and mass-normalized spectra use identical Fourier modes. `core_topK_recall` measures spatial ranking using the teacher count only during evaluation. The separate `core_recall` and `core_precision` apply the physical xHI > 0.9 threshold.

## Development measurements on the 32³ grid

In the 256 cMpc controls, each fold trained on one seed and evaluated the other (2821 or 2822). The archive contains seven true coeval redshifts per seed. The late stress experiment interpolated the native source, capacity and ES grids between z = 6.5 and 6.0, then ran the finite photon-conserving solver and frozen v2 on each new input. Test fields at the seven intermediate redshifts were always from the opposite seed. The following results pool those 14 test snapshots after including the seven intermediate snapshots of the training seed. MAE is averaged equally over snapshots; counts accumulate across redshift. The two realizations were inspected during model development.

| Method | TP | FP | FN | Mean field MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen v2 | 71 | 0 | 43 | 0.000823 |
| Continuous amplitude, frozen budget | 105 | 2 | 9 | 0.000825 |
| Local gain, learned budget | 97 | 2 | 17 | 0.000360 |
| Continuous amplitude, learned budget | 109 | 4 | 5 | 0.000372 |

At z = 6.375 both frozen predictions ranked all of the teacher's highly neutral cells in the top K. Only 2 of 7 (seed 2821) and 0 of 3 (2822) exceeded 0.9. The amplitude model with a learned budget recovered all ten, with one false positive. The worst raw low-k power errors at this redshift were 1.42% and 3.70%, respectively. Across the 14 stress snapshots the model missed the 1% requirement in at least one shell at every snapshot. Training the same model on only the seven original snapshots recovered 69 of 114 cells in the same test. Sampling the transition in the training histories materially affects these results.

Each run writes the per-epoch measurements for all nine methods to `rows.csv`. The seven-coeval experiment uses the original archived prediction. Both interpolated designs use frozen v2 recomputed from the release. Reproduce all three designs in the prepared series environment from the checkout:

```bash
check=research.pc_analytic_emulator.late_campaign.island_runtime.check_correction_tail
paired=research.pc_analytic_emulator.late_campaign.island_runtime.correction_eval
python3 -m "$paired" --controls "$PC_LATE_PARENT/bundle/controls" --train-seeds 2821 --eval-seeds 2822 --out coeval_n32_2822
python3 -m "$paired" --controls "$PC_LATE_PARENT/bundle/controls" --train-seeds 2822 --eval-seeds 2821 --out coeval_n32_2821
python3 -m "$check" --controls "$PC_LATE_PARENT/bundle/controls" --v2-release "$PC_LATE_V2" --out sparse_n32
python3 -m "$check" --controls "$PC_LATE_PARENT/bundle/controls" --v2-release "$PC_LATE_V2" --out dense_n32 --include-intermediate-training
```

## Apply the trained model

In the prepared series Python environment, from the checkout, point to a paired native snapshot and its frozen-v2 prediction. This command runs without teacher fields.

```bash
out=${PC_CORRECTION_ROOT:-/g/data/qp00/sz4640/21cmfast_runs/pc_correction_L256_N128_v1}
python3 -m research.pc_analytic_emulator.late_campaign.island_runtime.correction_predict \
    --model-file "$out/reports/model.json" --model amplitude_learned_budget \
    --native /path/to/native/source.npz --redshift 6.25 \
    --baseline /path/to/emulator/fields.npz --output /path/to/correction.npz
```

The native metadata and frozen-v2 report are read from their respective field directories. The output includes `xHI`, `xHII`, the signed `delta_xHI` correction and photon-ledger information.
