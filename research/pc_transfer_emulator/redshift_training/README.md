# Redshift coverage of the opacity fit

The late fit uses coevals at z = 7, 6.5, 6.25 and 6. The full-history fit draws from all 48 Gadi validation redshifts between 20 and 3. Both fits use training seed 34791 at 256 cMpc with a 128³ grid and 384³ initial conditions, 54,888 photon interactions sampled without replacement, and the same 15-knot ReLU basis. The late arm is refitted at this resolution. The published weights remain available for the earlier 64-seed benchmark.

The collector samples the independent teacher at the photon–cell crossings where the deployed collision law uses its finite-opacity response. Per-snapshot sampling is stratified in opacity. Each arm divides its budget equally across contributing redshifts until a snapshot runs out of available interactions, then distributes its remaining quota across the other redshifts. Snapshots with zero eligible interactions contribute zero labels. The fit manifest records the eligible, retained and selected counts to show the actual redshift coverage.

Run on a Gadi login node from the Git checkout:

```bash
module load python3/3.12.1
python3 -m research.pc_transfer_emulator.redshift_training.submit
```

The launcher prints the campaign directory and PBS job IDs. It pins the checkout revision on first submission. Run the same command again to resume interrupted stages. Each worker requests 32 CPUs. The native inputs for the 64 evaluation seeds come from the earlier validation campaign. Each evaluation job computes one independent teacher field per redshift and scores both frozen fits against it. It preserves the original morphology, power and photon-ledger thresholds, including exact saturation at the endpoint.

The default output root is `/g/data/qp00/$USER/21cmfast_runs/pc_redshift_training_v1`. Under the pinned commit directory, `fits/training.json` records both fits, `logs/` holds PBS output, and `reports/` contains `summary.json`, `per_epoch.csv`, `per_redshift.csv` and `per_seed.csv` once all paired rows exist. A negative `mean_MAE_full_minus_late` indicates lower mean field error for full-history training. Compare core FP/FN and raw and normalized power separately.

The launcher accepts `PC_REDSHIFT_ROOT` for a separate experiment, `PC_VALIDATION_ROOT` for the existing validation campaign, `PC_LATE_PARENT` for the production runtime and `PC_TRAIN_NATIVE` for a reusable training-seed replay directory.
