# High-resolution neutral-field calibration on Gadi

Run from a checkout containing the candidate and the previously installed
`Gadi_PC_L256_z20_to_3`, `Gadi_PC_L256_Emulator_v2` and portable L256 runtime.

```bash
bash research/pc_analytic_emulator/late_campaign/submit.sh
```

This submits eight field-generation jobs, one fit, three independent
scoring jobs and a final report. Each PBS job requests a single 32-core node, 128 GB and 24 h.
Each new 256 cMpc realization uses a 128³ ionization mesh and a 384³ initial
density mesh. The 43 redshifts consist of the existing 35 outputs from 20 to 3
at intervals of 0.5 and eight additional outputs in 7 to 6, giving intervals of
0.1 there. The 32-thread teacher independently solves the frozen coeval problem
at each epoch. Frozen v2 receives only the native inputs at inference time.

| Split | Seeds | Use |
| --- | --- | --- |
| Training | 341101–341104 | Fit budget and spatial parameters |
| Validation | 341201, 341202 | Measure out-of-sample accuracy |
| Blind | 341301, 341302 | Score a frozen candidate on independent realizations |
| Regression | 95417 | Replay the previously diagnosed 35 outputs from their saved fields |

The three scoring jobs use the same frozen model. A failed scientific
criterion gives a nonzero exit status after saving the report. Read all three
reports. A pass on the diagnosed realization measures reproducibility of the
repair. Use the independent-seed reports to assess generalization. If the
candidate is revised using blind results, reserve new seeds for another blind
evaluation.

The default output is
`/g/data/qp00/sz4640/21cmfast_runs/late_emulator_N128_v1`.
`protocol.json` records the split, geometry, redshift grid and implementation
digests. `manifest.json` records the native input, teacher label and frozen-v2
prediction for each seed and redshift. `candidate.json` and `model.sha256`
freeze the fit. The overall outcome is in `reports/decision.json`. The measurements are in `reports/validation.json`,
`reports/blind.json` and `reports/regression.json`. All eight new 43-epoch
native/teacher/v2 field archives are retained in the campaign output.

Set `PC_LATE_ROOT` to use another output directory. The four optional inputs
`PC_LATE_PARENT`, `PC_LATE_SERIES`, `PC_LATE_V2` and `PC_LATE_REGRESSION`
override the portable parent, series code release, frozen v2, and existing
diagnosed seed run, respectively. Submitting the same configuration again
reuses active jobs, verified completed epochs and an already frozen fit.

## Model and measurements

The [technical summary](VALIDATION.md) gives the fitted quantities, the
low-resolution cosmological blind results, and the target-resolution planar
stress test. In the original z=6.5 regression the decision requires improved
voxel MAE and complex low-k residual, non-increased phase disagreement, and
eight measured shells each within 1% of the teacher. At z=6 the predicted
neutral field must vanish everywhere. The seed-level averages and these two
snapshot checks both contribute to the overall decision.

## Inference on a new native snapshot

From the checkout, in the prepared Python environment with the series adapter
and frozen parent source on PYTHONPATH, run the following. Replace the native
snapshot and destination with the actual paths. Use weights trained on the
same geometry and native binary.

```bash
campaign=research/pc_analytic_emulator/late_campaign
root=/g/data/qp00/sz4640/21cmfast_runs/late_emulator_N128_v1
python3 "$campaign/candidate_entry.py" predict \
    --model "$root/candidate.json" --redshift 6.5 \
    --native /path/to/native/seed/z6p5/source.npz \
    --v2-release /g/data/qp00/sz4640/Gadi_PC_L256_Emulator_v2 \
    --output /path/to/new_prediction
```

The output directory contains `fields.npz` and `report.json`.
If a frozen v2 snapshot already exists, supply `--baseline /path/to/v2/fields.npz`
in place of `--v2-release`.
