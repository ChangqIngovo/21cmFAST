# Verify the late neutral islands on Gadi

From the 21cmFAST checkout on branch `late-neutral-emulator`, submit the paired comparison on a Gadi login node.

```bash
git pull --ff-only origin late-neutral-emulator
bash research/pc_analytic_emulator/late_campaign/submit_verify_late.sh
```

Each PBS job requests one 32-core node, 128 GB and 24 hours. The launcher uses the L256 native/teacher runtime, the series and frozen v2 releases, and the saved 35-epoch archive for seed 95417 at the paths in the [campaign configuration](../README.md). It prints the job IDs and the output directory. Repeat the submission command to resume the same experiment.

| Seeds | Redshifts | Purpose |
| --- | --- | --- |
| 77011, 77012 | 6.5 | Fit the two spatial models and their local neutral-inventory correction |
| 77011, 77012, 77013 | 7, 6.5, 6.25, 6 | Calibrate the shared budget and test whether training data support an exact endpoint rule |
| 77021 | 7, 6.5, 6.25, 6 | Compare both frozen fits with v2 on the previous validation realization |
| 95417 | 20 to 3, step 0.5 | Replay the previously diagnosed realization with its archived native, teacher and frozen v2 fields |

The workflow refits the two checked-in wavelet and scattering architectures on the installed Gadi release. Both families are scored even if a shell exceeds 1%. The fitted weights, model digests, training labels and whether an endpoint rule was learned are saved in `models/freeze.json` and its adjacent model files. For predictions the models consume the native fields and frozen v2. The reference field enters only training and scoring.

Outputs default to `/g/data/qp00/sz4640/21cmfast_runs/verify_late_L256_N128_v1`. Set `PC_LATE_ROOT` to choose another directory. Read `reports/seed95417.csv` and `reports/seed77021.csv` for one row per method and redshift. The JSON files with the same stems include individual shell errors, exact photon accounting, and `focus_checks` for each candidate. Scientific failures remain visible in the reports when a PBS job exits successfully.

At z = 6.5 the principal morphology diagnostics are the counts, precision, recall and intersection-over-union of cells with xHI > 0.9. The xHI ≥ 0.5 mask and the eight low-k shell powers are evaluated separately. At z = 6 the exact number of nonzero predicted cells tests full ionization; relative power error is undefined if the reference has zero power. The `predictions/` directory retains both fitted xHI and xHII cubes for these two snapshots of each scoring seed.

```bash
out=/g/data/qp00/sz4640/21cmfast_runs/verify_late_L256_N128_v1
awk -F, 'NR==1 || $2==6.5 || $2==6' "$out/reports/seed95417.csv"
```
