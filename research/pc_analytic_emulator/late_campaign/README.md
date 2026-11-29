# High-resolution neutral-field calibration on Gadi

The [native-to-PC neural network](neural_runtime/NEURAL.md) trains from paired full histories and evaluates the signed correction, late neutral structure and low-k power on separate seeds. Submit it with `bash research/pc_analytic_emulator/late_campaign/submit_neural.sh`.

The [model comparison and validation results](model_search/README.md) include the frozen weights, paired tests and unresolved cases.

## Learn the photon-conserving correction

The [paired correction experiment](island_runtime/CORRECTION.md) learns the signed change from the native ES field across the reionization history. It measures how much error comes from the global photon budget, the spatial allocation, and the amplitude of the remaining neutral islands. Submit the 256 cMpc comparison with `bash research/pc_analytic_emulator/late_campaign/submit_correction.sh`.

## Compare compact inputs and cell weights across redshift

The [full-history ablation](island_runtime/CORE_WEIGHT_ABLATION.md) compares eight reweighted fits and a no-new-network control. Run `bash research/pc_analytic_emulator/late_campaign/submit_core_weights.sh` from the checkout.

## Resolve the last neutral islands

The [late island experiment](island_runtime/README.md) fits the z = 6.25 regime, compares five reconstructions and tests two new z = 20 to 3 histories on the 128³ grid. Submit with `bash research/pc_analytic_emulator/late_campaign/submit_islands.sh`.

## Verify the late neutral cores on the original realization

Run `bash research/pc_analytic_emulator/late_campaign/submit_verify_late.sh` to refit the fixed wavelet and scattering MLPs and compare both with the frozen v2 model. The job replays the original seed 95417 at all 35 redshifts and checks the number and overlap of xHI > 0.9 cells at z = 6.5 and the number of surviving neutral cells at z = 6. The reports include the separate validation seed 77021. [Setup and output columns](verify_runtime/README.md)

## Compare model families and test a frozen winner

Run the search from this checkout in the existing L256 Gadi installation.

```bash
bash research/pc_analytic_emulator/late_campaign/submit_search.sh
```

The 256 cMpc runs use a 128³ ionization mesh, a 384³ initial density mesh and
one 32-core node per job. Four seeds (341101–341104) supply training labels.
Two validation seeds (341201, 341202) determine eligibility. Among eligible
models the ranking minimizes mean voxel MAE for partially neutral snapshots
with mass-weighted xHI at most 0.2, giving both seeds equal weight. Mask
disagreement, complex brightness RMS and worst active low-k shell error break
ties in that order. The 1% per-shell gate also covers partially neutral
snapshots down to mass-weighted xHI = 0.02. All eight training, validation and blind
realizations cover 43 snapshots from z=20 to 3, with Δz=0.1 from z=7 to 6.

Only the selected, frozen weights are evaluated on the previously diagnosed
seed 95417 and two fresh blind seeds, 341401 and 341402. When no candidate
passes validation, the campaign writes a failed decision and leaves the
blind and regression scoring unopened. The search reuses matching completed
training and validation seed archives from the earlier campaign; it generates
any missing fields. The two blind seeds are separate from the earlier
341301/341302 split.

The default output is `/g/data/qp00/sz4640/21cmfast_runs/emulator_search_L256_N128_v1`.

| Output | Meaning |
| --- | --- |
| `search/selection.json` | Validation comparison and eligibility decision |
| `candidate.json` | Frozen winner, present after a successful selection |
| `reports/validation.json` | Full validation measurements for the winner |
| `reports/regression.json`, `reports/blind.json` | Finalist on the diagnosed realization and fresh seeds |
| `reports/decision.json` | Overall outcome, split coverage and checks on the original z=6.5 and z=6 errors |

The model and reports carry the same source, manifest and selection hashes
throughout scoring. Re-running the command reuses active jobs, verified
seed archives and frozen stages. `PC_LATE_ROOT` sets the new output directory.
`PC_LATE_FIELD_CACHE` sets the location of an earlier N128 field campaign.
`PC_LATE_PARENT`, `PC_LATE_SERIES`, `PC_LATE_V2` and `PC_LATE_REGRESSION`
have the same meaning as in the single-model workflow below.

In the prepared compute environment, inference on a new native realization uses
the frozen search winner and the original v2 release.

```bash
campaign=research/pc_analytic_emulator/late_campaign
root=/g/data/qp00/sz4640/21cmfast_runs/emulator_search_L256_N128_v1
python3 "$campaign/search_runtime/entry.py" predict \
    --model "$root/candidate.json" --redshift 6.5 \
    --native /path/to/native/seed/z6p5/source.npz \
    --v2-release /g/data/qp00/sz4640/Gadi_PC_L256_Emulator_v2 \
    --output /path/to/new_prediction
```

### Check island connectivity and chord lengths after scoring

The optional topology diagnostic uses the winner, its v3 incumbent and frozen
v2 on the same partially neutral snapshots. It counts face-connected islands
across periodic box boundaries and compares the distributions of contiguous
neutral segments along all three coordinate axes. Each chord has equal
weight. A fully neutral periodic line contributes one chord censored at the
box length. Connected-component counts, overlap of the teacher’s largest
island, and chord-CDF errors are recorded outside the ranking.

```bash
python3 "$campaign/search_runtime/morphology.py" \
    --manifest "$root/manifest.json" --model "$root/candidate.json" \
    --score "$root/reports/blind.json" --output "$root/reports/blind_morphology.json"
```

## Reproduce the single-model calibration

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
