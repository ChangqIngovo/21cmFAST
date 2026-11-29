# Last neutral islands in a 256 cMpc box

This experiment tests recovery of the remaining neutral structures, including the previously inspected seed 77021. At z = 6.25 its finite photon-conserving teacher has 5,494 cells with xHI > 0.9. Frozen v2, the wavelet MLP and the scattering MLP each recover zero. The worst low-k shell errors are 19.30%, 45.41% and 38.35%, respectively. At z = 6 both MLPs recover the fully ionized field.

## Run on Gadi

Run the following from the existing 21cmFAST checkout on the Gadi login node.

```bash
git switch late-neutral-emulator
git pull --ff-only origin late-neutral-emulator
bash research/pc_analytic_emulator/late_campaign/submit_islands.sh
```

The launcher submits 12 PBS jobs. Eleven request one node with 32 CPUs and 128 GB. The final summary uses one CPU and 4 GB. The two independent field-generation jobs wait for the model weights and development selection to be frozen. Resubmitting the same command resumes this experiment. The launch script checks and snapshots the checkout. The input archives are reused from the earlier L256 runs.

| Purpose | Seeds | Redshifts per seed |
| --- | --- | --- |
| Fit the late reconstruction and inventory | 77011, 77012, 77013 | 10 each. Reuse 7, 6.5, 6.25 and 6. Add 6.4, 6.35, 6.3, 6.2, 6.15 and 6.1. |
| Check known failures and select candidates | 77021, 95417 | 4 and 35, respectively. Seed 95417 uses its measured grid from 20 to 3 at intervals of 0.5. |
| Test on independent initial conditions | 88231, 88232 | 46 each. Cover 20 to 3 at intervals of 0.5, with intervals of 0.1 from 7 to 6 and additional outputs at 6.35, 6.25 and 6.15. |

Each seed has one realization of the initial density field. All methods consume paired snapshots on the same 128³ ionization mesh, with a 384³ initial density mesh. Each photon-conserving label comes from the finite coeval teacher used by the earlier L256 experiment. This measures emulation error relative to that solver. Numerical convergence of the teacher is a separate question.

## Model

The five predictions are frozen v2, the original wavelet and scattering MLPs, and two new candidates. Both new candidates first estimate the total neutral hydrogen mass from native quantities. The fit calibrates the wavelet prediction above the photon-budget floor with a local regression in wavelet mass, native ES mass and photon load. Leave-one-training-seed-out error selects the smoothing width and includes the original inventory as a possible choice. The pass-through for an exactly saturated wavelet field preserves its endpoint decision. A premature saturation by that parent remains possible and is scored.

The ordinal model ranks cells using the native ES, v2 and wavelet fields, density and photon load, and their periodic neighbourhoods. It learns the fraction of the local neutral capacity that survives. Its training samples balance dark cells, fronts and neutral cores. A learned distribution of neutral mass across the ranked cells places the independently predicted inventory within local absorption bounds. The anchor-rank control uses the same inventory and allocation with the original wavelet cell ranking. This comparison isolates the contribution of learning island locations.

The correction is active only when v2's mass-weighted neutral fraction is below 0.15, with a smooth transition between 0.10 and 0.15. Inside that interval of applicability, training snapshots also determine how much to retain from the wavelet prediction at a given neutral fraction. Predictions use native quantities and frozen weights. Teacher fields enter fitting, development selection and scoring only.

## Selection and measurements

The weights use three training seeds. The two previously inspected seeds provide the development comparison. The selection records the eligible method with the lowest mean voxel MAE over partially neutral late snapshots, weighting the two seeds equally. It records separate full-history and late-only selections. Where no method qualifies, it still records a diagnostic ranking. Both fresh realizations are then scored with the same fixed models.

For partially neutral fields the eight reference shells use the same modes of B = (rho / mean(rho)) xHI in every method. Each shell must be within 1% of the finite teacher for both the original power and the power of B / mean(B). The latter measures spatial power after adjusting for each field's own mean neutral mass. At exact teacher saturation relative power is undefined. The predicted neutral field must be exactly zero. Extended bands to half-Nyquist and Nyquist are reported separately.

For teacher mass-weighted xHI ≤ 0.2, a core is a cell with xHI > 0.9. For epochs with cores, this experiment sets precision and recall targets of 90% each and checks that recall and IoU do not fall below the original wavelet values. When the teacher has no cores, invented cores fail the corresponding check. The reports also give voxel MAE, the low-k complex residual, the photon ledger and the fraction of predicted neutral mass outside teacher support defined at xHI > 0.000001. Cores are counted by voxel.

## Measured 32³ development control

The compact control fits the wavelet and new heads on seed 2821 and evaluates them on seed 2822 in a 256 cMpc box. The z = 6.5 and 6 inputs are archived coeval fields. The seven intermediate cases interpolate the native inputs between the endpoints and recompute both finite photon transport and v2. These tests exercise the last few neutral cells. The budget calibration requires multiple training seeds and therefore defaults to the anchor inventory in this single-training-seed control.

| z | Teacher core cells | Wavelet TP / FP | Ordinal TP / FP | Wavelet worst low-k error | Ordinal worst low-k error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6.5 | 56 | 55 / 1 | 55 / 7 | 0.20% | 1.25% |
| 6.4 | 6 | 1 / 0 | 6 / 2 | 14.63% | 13.89% |
| 6.375 | 3 | 3 / 2 | 3 / 0 | 32.21% | 26.57% |
| 6.35 | 0 | 0 / 3 | 0 / 1 | 43.51% | 37.98% |
| 6.25 | 0 | 0 / 0 | 0 / 0 | 98.75% | 98.75% |
| 6 | 0 | 0 / 0 | 0 / 0 | undefined | undefined |

Across nine cases the mean voxel MAE is 0.000670 for frozen v2, 0.000716 for wavelet, 0.000761 for the wavelet-rank control and 0.000861 for ordinal. At z = 6.4, correcting the total neutral mass out of the comparison gives a worst shell error of 7.83% for wavelet and 15.97% for ordinal. [Full per-epoch measurements](development_n32.json). Both reproduce exact endpoint saturation. At z = 6.25 this coarse control has residual neutral material and zero core cells. The high-resolution seed 77021 has 5,494 cores at the same redshift. Its recovery requires measurement on the high-resolution field. In a teacher refinement check at z = 6.375 in the coarse seed 2822, all three core locations persisted after increasing the number of directions from 96 to 384 and the exposure steps from 32 to 64.

To reproduce the coarse check in the prepared physics environment, expose the series adapter on PYTHONPATH and run from the checkout.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m research.pc_analytic_emulator.late_campaign.island_runtime.check_n32 \
  --controls "$PC_LATE_PARENT/bundle/controls" --v2-release "$PC_LATE_V2" \
  --threads 2 --output n32_check.json
```

## Read the results

The last PBS job writes the summary automatically. To reproduce it from the four per-seed reports, run the following.

```bash
root=/g/data/qp00/sz4640/21cmfast_runs/islands_L256_N128_v1
python3 research/pc_analytic_emulator/late_campaign/island_runtime/summary.py --root "$root"
```

| File relative to the output directory | Contents |
| --- | --- |
| `models/freeze.json`, `models/island_weights.json` | Training input identities and frozen fitted weights |
| `models/selection.json` | Development rankings, eligible candidates and input report hashes |
| `reports/seed77021.csv` | The four previously inspected snapshots, including z = 6.25 |
| `reports/seed95417.csv` | All 35 previously inspected epochs from z = 20 to 3 |
| `reports/seed88231.csv`, `reports/seed88232.csv` | Each independent realization, with per-model and per-epoch metrics |
| `reports/seed*.json` | Per-shell signed power error, mean-normalized power error, cross-correlation, and failing criteria |
| `reports/summary.json` | Outcomes for both fresh histories and late-only outcomes, with the limiting seed and redshift |
| `predictions/` | Reconstructed fields for the two new models at z = 6.5, 6.25 and 6 wherever sampled |
| `logs/` | PBS stdout and stderr, by stage and seed |

The parent directory can be changed with `PC_ISLAND_ROOT`. The original paired field cache defaults to `/g/data/qp00/sz4640/21cmfast_runs/verify_late_L256_N128_v1` and can be supplied with `PC_ISLAND_CACHE`. The four original release paths accept the same overrides as `submit_verify_late.sh`.

## Predict a native snapshot

From the prepared physics Python environment with the series adapter on PYTHONPATH, run the following after fitting. For an experimental prediction, give the method explicitly. Omitting the model uses the full-history development selection when one has qualified.

```bash
python3 research/pc_analytic_emulator/late_campaign/island_runtime/predict.py \
  --root "$root" --native /path/to/native/source.npz --redshift 6.25 \
  --v2-release /g/data/qp00/sz4640/Gadi_PC_L256_Emulator_v2 \
  --model ordinal --output /path/to/new_prediction
```

An existing paired v2 prediction can be supplied with `--baseline /path/to/v2/fields.npz`. The output includes the reconstructed fields and a ledger independently recomputed from the saved arrays.
