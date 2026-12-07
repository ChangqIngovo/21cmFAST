# Late neutral structure at fixed and learned photon inventories

This experiment tests two changes to the frozen 12-seed native ES → photon-conserving emulator. In the measured 128³ teacher-mass diagnostic, supplying the correct neutral inventory reduced the mean late-development field MAE from 0.02281 to 0.00838. At redshift 6.25 it recovered zero of the 578 missed grid cells with teacher neutral fraction above 0.9. Eleven of fourteen late development snapshots had teacher mass outside the original gain range.

| Arm | Box-wide neutral fraction and photon reserve | Spatial allocation |
|---|---|---|
| `baseline` | Original budget | Original decoder |
| `budget_only` | Learned inventory correction | Original decoder, evaluated at the new inventory |
| `spatial_only` | Original budget | Learned spatial correction |
| `joint` | Learned inventory correction | Learned spatial correction |

The budget head learns the residual in the atom-weighted neutral fraction within the interval allowed by the photon count and local upper bounds. It uses a locally weighted affine ridge fit on three scalar features derived from the native ES, source and atom fields. The spatial head has eight derived input features and sixteen hidden units with tanh activations. It learns a bounded residual from the parent field, native fields and their periodic three-cell-wide neighbourhoods. The per-cell correction amplitude depends on neutral material in the cell and its neighbours, and on the box inventory. This limits redistribution when only a few neutral cells survive. Training uses Adam for fourteen epochs with a continuous Charbonnier loss after projection and an auxiliary loss before projection. Both missed and spurious high-neutral cells receive extra training weight. The final field is projected onto the arm's neutral inventory subject to the cell bounds. The PC reference supplies training labels and evaluation metrics. Each arm uses native information to predict its field and photon reserve.

Run the following from the updated Git checkout on Gadi after the 12-seed fit and its paired teacher-mass diagnostic have completed.

```bash
bash research/pc_correction_ablation/submit.sh
```

The job reads the original 552 training snapshots (12 seeds × 46 redshifts). It scores all four arms on the 48 snapshots of development seed 88231 and on the same 12 fixed in-sample late snapshots used in the diagnostic. The development seed has already informed this design. An independent seed is needed for a blind performance estimate.

Products are written to `$PC_SAMPLING_ROOT/diagnostics/correction_ablation_n12/`. The default sampling root is `/g/data/qp00/sz4640/21cmfast_runs/pc_neural_L256_N128_sampling_v1`.

| File | Contents |
|---|---|
| `summary.json` | Field, mass, precision/recall and power statistics by arm and split, including the development snapshot at redshift 6.25 |
| `rows.csv` | Per-snapshot metrics, high-neutral cells recovered or newly missed, false positives, and the number of teacher cells excluded by the local upper bound |
| `shells.csv` | Per-shell raw and mass-normalized spectral errors on matched modes |
| `heads.json`, `outputs.json` | Fitted corrections and checksums tying the reports to the inputs and code |

The high-neutral mask uses a strict cut at 0.9. Its precision and recall thresholds are both 95%. The spectral test requires every defined acceptance shell in the eight-shell low-k band to meet the 5% tolerance in both raw and normalized power, with all eight shells present. Empty teacher masks and zero-signal spectra are accounted for separately in the metrics.
