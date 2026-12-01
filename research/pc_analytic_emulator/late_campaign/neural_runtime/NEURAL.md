# Native-to-PC neural correction

A paired example contains the native excursion-set neutral fraction, cumulative source photons, hydrogen atom capacity and a finite photon-conserving (PC) teacher at the same redshift and initial conditions. The continuous target is the signed difference `xHI_PC − xHI_ES`. The teacher supplies the training labels. Inference reads three native grids, redshift and box geometry. Each full history consists of independent frozen coeval photon budgets sampled at successive redshifts.

## Network and training

The fixed angular encoder uses the native photon excess and atom capacity to estimate near and distant incoming exposure on a periodic mesh. This makes transport information available to both neural heads and contributes to the cost of each prediction. The number of external grids is three. The spatial head derives additional local features from those grids.

The global head predicts a fractional adjustment to the distant dose from two box averages, emitted photons per atom and the fraction of cells with local source above capacity. Its hidden layer uses up to 24 thin-plate radial basis functions and its output has an affine skip connection. Each training target is the dose adjustment that reproduces the paired teacher neutral mass within native bounds. A regularized least-squares fit determines centers and output weights. Clipping the resulting per-cell deficit gives a mass-weighted neutral fraction and a corresponding independent reserve of unabsorbed photons. The spatial head receives no teacher mass during prediction.

The spatial head uses a 13→24→16→1 MLP with tanh hidden activations and a linear output. Its 753 parameters estimate a dose-dependent residual from native exposure, density, redshift and periodic spatial contrasts. The encoder uses 96 directions and 16 fixed-depth updates. For a nonempty native dose estimate below 0.06 neutral mass, the late-stage term continues the same angular calculation for up to 16 further updates. Four fitted linear coefficients describe the near and far doses and their changes across these two depths. Their spatial contribution ramps up as the native dose estimate goes from 0.06 to 0.02.

When little neutral material remains, two neighboring cells can receive a similar total dose at different times in the finite teacher's 32-step exposure calculation. Eight additional fitted coefficients use near and far angular arrival information to refine the continuous neutral fraction of cells selected from the native estimate. The fit emphasizes errors near 0.9 with a smooth weight. The projection reserves a fraction of each locally calibrated value and allocates the rest of the predicted neutral mass over the grid. If those reserved values are incompatible with the global inventory, the whole bounded field participates in the projection. This gives 765 spatial parameters when both terms are fitted. The same model operates at every redshift.

A bounded projection shifts neutral log-odds to match the predicted mass while respecting each cell's absorption bound. The final grid and predicted reserve are checked against the native emitted photon count. A small ledger residual demonstrates internal photon accounting. Agreement with the finite teacher is measured separately using neutral mass, field morphology and power.

Training weights all snapshots equally. A continuous pseudo-Huber field loss (scale 0.03) increases sensitivity to neutral material using a smooth weight proportional to teacher `xHI^8`. The full-box loss adds the raw and mass-normalized log power-ratio losses with coefficient 0.04. Gradients pass through the final bounded projection. The discrete cut `xHI > 0.9` defines a validation statistic for the same continuous prediction.

The default spatial fit uses Adam with 45 sampled passes (up to 4,096 cells per snapshot, initial learning rate 0.0025), followed by two full-box gradient updates at 0.0005. The dose skip uses bounded-field least squares. The forward pass uses no archived emulator weights or paired teacher fields.

## Run on Gadi

From the 21cmFAST checkout with the prepared `pc32_L256_64seeds_portable_v1` runtime and `Gadi_PC_L256_z20_to_3` series under the existing project paths, run

```bash
git switch late-neutral-emulator
git pull --ff-only origin late-neutral-emulator
bash research/pc_analytic_emulator/late_campaign/submit_neural.sh
```

The launcher prepares the native and PC histories, fits fresh weights, freezes them before evaluation and writes one set of reports. The box is 256 cMpc with a 128³ ionization grid and a 384³ initial density grid. Each training seed covers 46 coeval outputs from z=20 to 3, with extra sampling between z=7 and 6. The three evaluation histories include two additional coeval redshifts, z=6.325 and 6.275, for 48 outputs per seed. Training uses seeds 77011, 77012 and 77013. Evaluation uses 77021 (regression), 88231 (development) and 88241 (reserved for this fit). The PBS jobs are serialized within the 32-core allocation.

The default output directory is `/g/data/qp00/sz4640/21cmfast_runs/pc_neural_L256_N128_v1/reports/`. `model.json` stores the fitted parameters, training source hashes and native-physics identity. `rows.csv` contains per-snapshot field errors, neutral-cell precision and recall, component counts, power errors and the photon ledger. `shells.csv` gives the individual shells, mode counts and signed errors. `summary.json` records failures by seed, epoch and metric. `passed_full_history_with_blind` is evaluated only on the complete qualifying high-resolution campaign.

For a single prediction, supply the frozen neural model, a native input archive and its adjacent `native.json` receipt:

```bash
python3 -m research.pc_analytic_emulator.late_campaign.neural_runtime.serve \
  --model "$REPORTS/model.json" --native "$SNAP/source.npz" --output "$OUT/prediction.npz"
```

The output includes the continuous neutral and ionized fractions, their signed neutral correction relative to native ES, and an independently checked photon ledger. To reproduce the 32³ two-seed development experiment from archived controls, run the following from the checkout with the prepared physics runtime on the Python path. Each directory under `$CONTROLS` must contain its original native and teacher receipts.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -m \
  research.pc_analytic_emulator.late_campaign.neural_runtime.check_native \
  --controls "$CONTROLS" --out "$OUT/two_seed_development" --threads 4
```

## Training-set size at 128³

After the original neural campaign completes, submit the nested training-set comparison from the same checkout:

```bash
bash research/pc_analytic_emulator/late_campaign/submit_sampling.sh
```

| Training histories | Training seeds added at this size | Paired snapshots |
|---:|---|---:|
| 3 | 77011, 77012, 77013 (published weights) | 138 |
| 6 | 77014, 77015, 77016 | 276 |
| 12 | 77017, 77018, 77019, 77020, 77022, 77023 | 552 |

Each added seed uses its own initial conditions, the same 46 redshifts and the original finite teacher. All fits use the production network, loss, optimizer settings and epochs. Larger training sets take more optimizer steps per epoch. Every fit is scored on the same 48 coeval fields of development seed 88231. Twelve in-sample measurements on the three original training seeds at redshifts 6.5, 6.4, 6.25 and 6.1 measure how well each fit reproduces its own training labels.

The default output is `/g/data/qp00/sz4640/21cmfast_runs/pc_neural_L256_N128_sampling_v1`. Each fit publishes `fits/n{3,6,12}/rows.csv` and `training_late.csv`. The final `reports/learning_curve.csv` compares all development epochs, the 14 development epochs from z=6.9 to 6.1, and the fixed in-sample fields. `reports/late_epochs.csv` includes counts and per-epoch errors. `reports/summary.json` records paired differences. For teacher masks with high-neutral cells, the comparison counts epochs for which both precision and recall reach 95%. For nonzero teacher fields it counts epochs for which all eight original low-k shells agree within 5% in both raw and normalized power. Empty masks and exact saturation have separate counts.

Jobs run serially with 32 CPUs. The 6- and 12-seed fits request 256 GB and 384 GB on hugemem, respectively. Re-running the submission command reuses verified completed stages. The source run and its frozen model are read from `PC_NEURAL_ROOT`. Set `PC_SAMPLING_ROOT` to choose a different output directory.

## Acceptance

For each positive-mass teacher, every one of the eight defined low-k shells in the original validation band must agree to 5% in both raw brightness power and the power after independently normalizing both fields by their own mean. Brightness here is `B = xHI × capacity / mean(capacity)`. Per snapshot, both precision and recall for `xHI > 0.9` cells must reach 90% if the teacher has any. An empty teacher neutral-core mask requires an empty predicted mask. Exact saturation and the absolute late brightness check cover vanishing power. Every epoch must also satisfy the field and neutral-mass tolerances, the local bounds and the relative photon ledger tolerance of 1e-10. The finite teacher defines the comparison target. Its resolution convergence is a separate experiment.

| Additional per-snapshot check | Teacher mass-weighted xHI ≤ 0.05 | Teacher mass-weighted xHI > 0.05 |
|---|---:|---:|
| Maximum field MAE | 0.01 | 0.03 |
| Maximum absolute mass-weighted xHI difference | 0.002 | 0.005 |
| Maximum low-k complex brightness residual, in units of the fully neutral reference rms | 0.01 | Diagnostic |
| Presence of a cell with xHI ≥ 0.5 | Exact | Exact |

The low-k cut is `0 < k < min(π/16 cMpc⁻¹, k_Ny/2)`. Higher-k shells are available separately in `shells.csv`. A model that agrees in all low-k shells can still disagree in the location or strength of individual neutral structures.

## Measured development results

In a 256 cMpc box with a 32³ ionization grid, seed 2821 trained the model evaluated on 2822, and vice versa. Each seed contributed seven archived native coeval snapshots from z=10 to 6 and seven additional native inputs interpolated between z=6.5 and 6.0. The finite teacher was run on every interpolated input. Both seeds were available during architecture development. The [per-snapshot results](development.csv) give cell overlaps and shell errors.

| Group | All checks passed | Nonzero snapshots passing both spectral tests | Worst raw shell | Worst normalized shell |
|---|---:|---:|---:|---:|
| Archived coeval | 14/14 | 12/12 | 1.065% | 1.138% |
| Late interpolated inputs | 14/14 | 14/14 | 3.223% | 3.164% |

The other two coeval snapshots reached exact saturation. Across the 28 snapshots, the mean field MAE was 0.000314 with a maximum of 0.000855. The maximum relative photon ledger residual was 7.88 × 10⁻¹⁶. On the late interpolated inputs the network recovered all 114 teacher cells with xHI > 0.9 and added one false positive. Frozen v2 recovered 71, missed 43 and added zero. On the same 26 nonzero snapshots, the counts satisfying both 5% spectral tests were 2 for native ES, 13 for frozen v2 and 26 for the new model.

Removing the eight arrival coefficients and their local allocation rule still passed both power tests on all 26 nonzero stages, but left one extra high-neutral cell at both z=6.375 and z=6.35 in seed 2821. Precision then fell to 7/8 and 6/7. The final model predicts 7/7 and 6/6, with no additional cells at either stage.

At z=6.25, the two 32³ development realizations both had zero teacher cells above 0.9. The original 128³ seed 77021 had 5,494 such cells at that redshift. Its spatial recovery is tested explicitly by the Gadi run.

## Frozen-model redshift check

Four additional inputs at z=6.325 and 6.275 were reserved from fitting and architecture selection. For each seed the native grids were interpolated between its z=6.5 and 6.0 outputs and the finite PC teacher was rerun. The trained opposite-seed model then scored each input. These are withheld redshifts of the same two 32³ realizations. The prospective test passed all criteria on 3/4 inputs.

| Seed | z | Worst raw shell | Worst normalized shell | High-neutral cells (TP / FP / FN) |
|---:|---:|---:|---:|---:|
| 2821 | 6.325 | 3.025% | 2.689% | 2 / 0 / 0 |
| 2821 | 6.275 | 1.197% | 1.946% | 0 / 0 / 0 |
| 2822 | 6.325 | 2.728% | 2.605% | 0 / 0 / 0 |
| 2822 | 6.275 | 8.131% | 1.240% | 0 / 0 / 0 |

In the failed snapshot, the predicted mass-weighted neutral fraction was 0.00011273 and the teacher gave 0.00011688, an underestimate of 3.55%. That amplitude error alone implies a 6.98% reduction in power. All eight raw shells were low by 6.94–8.13%. After independently normalizing each field by its mean, all eight agreed within 1.24%. The issue is the neutral inventory in a nearly exhausted box. Both extra redshifts are included in high-resolution evaluation and excluded from the training redshift list.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -m \
  research.pc_analytic_emulator.late_campaign.neural_runtime.check_intermediate \
  --controls "$CONTROLS" --models "$OUT/two_seed_development" \
  --out "$OUT/heldout_redshifts.json" --threads 4
```

## Inference cost

The following timings compare the final network with the finite PC teacher on the same resident 32³ inputs (seed 2822, two OpenMP threads, one BLAS thread). Each value is the median of three alternating runs after one warm-up. The neural column includes computing its angular features, local bound and projection, with the angular disk cache disabled. Compilation, native 21cmFAST generation and I/O are excluded.

| z | Finite teacher | Neural prediction | Teacher / neural |
|---:|---:|---:|---:|
| 6.5 | 8.03 s | 6.44 s | 1.25 |
| 6.375 | 7.77 s | 8.53 s | 0.91 |

On Gadi, preparation caches native angular features for reuse. Their first computation contributes to single-prediction latency even when the subsequent evaluation reads them from disk. Overall speedup on genuine 128³ inputs remains unmeasured.
