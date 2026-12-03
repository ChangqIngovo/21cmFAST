# Diagnosing the late neutral fraction

This paired test asks how much of the error of the published 12-seed emulator comes from the predicted neutral mass. It uses the 48 coeval snapshots of development seed 88231 and 12 fixed in-sample snapshots (seeds 77011–77013 at redshifts 6.5, 6.4, 6.25 and 6.1). The measured field is the continuous neutral fraction on the original 128³ grid in the 256 cMpc box.

Run from the updated Git checkout on Gadi:

```bash
bash research/pc_mass_diagnostic/submit.sh
```

The script submits one 32-CPU job using the existing sampling run (`PC_SAMPLING_ROOT` if set). It reads the sealed fit, input fields and finite teacher. The job replays the original predictions and checks their counts and numerical metrics against the published 12-seed rows. It then passes one teacher-derived scalar, the atom-weighted mean neutral fraction, to the frozen spatial decoder. The decoder distributes that inventory using the original local bounds and arrival-dependent allocation. The diagnostic output has no independent photon-reserve prediction. For a zero-mass teacher, the mass intervention fixes saturation by construction.

Results appear under `$PC_SAMPLING_ROOT/diagnostics/teacher_mass_n12/`:

| File | Measurements |
|---|---|
| `summary.json` | Paired results for the full and late development histories and for the in-sample fields. Includes the individual z=6.25 development result. |
| `rows.csv` | Mass, field MAE, precision/recall, connected components and per-cell changes in FN and FP for each pair. The gain diagnostics record whether the current global head could reproduce the teacher mass with any permitted scalar gain. |
| `shells.csv` | Per-shell errors and cross-correlation for both fields. The eight original low-k shells are marked as the acceptance band. |

For a nonzero teacher, let `m` be predicted neutral mass divided by teacher neutral mass. The mass-normalized power ratio in each shell is the raw power ratio divided by `m²`. Agreement within 5% in both ratios requires `sqrt(0.95/1.05) ≤ m ≤ sqrt(1.05/0.95)`. The paired projection tests whether allocating the correct mass also recovers the measured field and power.

A teacher mass outside the attainable gain range identifies a limitation of the current budget parameterization on that input. A reachable mass with a large baseline error points to the fitted global prediction. Persistent false positives, false negatives or shell errors with the corrected mass measure the discrepancy that remains in the frozen spatial allocation. These outcomes can occur at different redshifts in the same run.
