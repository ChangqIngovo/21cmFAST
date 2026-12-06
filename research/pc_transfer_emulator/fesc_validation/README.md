# Frozen opacity fit across escape-fraction models

This Gadi experiment tests the 128³ late opacity fit from the completed redshift-training campaign. It uses the original 256 cMpc geometry, 384³ initial conditions, 48 redshifts from 20 to 3, and three new seeds. Each seed uses the same initial density realization for all nine parameter combinations.

| Native 21cmFAST parameter | Values |
| --- | --- |
| F_ESC10_ACG (log10 escape fraction at 10¹⁰ solar masses) | −1.52, −1.22, −0.92 |
| ALPHA_ESC (escape-fraction power-law slope) | −0.5, 0, +0.5 |

21cmFAST regenerates the ACG cumulative photon source field for each pair of parameters. Every evaluation compares the frozen emulator to the finite PC teacher on the same source and absorber fields. The report verifies that the initial and evolved density fingerprints match across scenarios and that changing the escape fraction changes the native source history.

From the Gadi checkout:

```bash
module load python3/3.12.1
python3 -m research.pc_transfer_emulator.fesc_validation.submit
python3 -m research.pc_transfer_emulator.fesc_validation.submit status
```

The launcher submits one 32-CPU PBS job per parameter combination and seed. It reuses verified completed histories on restart. The jobs retain the production native thread count of one and use 32 threads for transport. The default root is `/g/data/qp00/$USER/21cmfast_runs/pc_fesc_L256_v1`; the launcher prints the pinned revision directory. The source weights default to `pc_redshift_training_v1/ec9163936a5f083d4346495a97a40050809bcc85/fits/late/model.json` beneath the user's runs directory. Override their location with `PC_FESC_MODEL` if needed; the byte hash is checked. Allow 40.5 GiB for native arrays plus space for transient 21cmFAST caches.

The final worker writes `reports/per_scenario.csv`, `per_epoch.csv`, `timings.csv` and `summary.json`. Strict failures retain their original endpoint, morphology, ledger and low-k criteria. Rows with exact saturation have no fractional power signal. The timing table separates cold native simulation and archiving from the downstream field predictions. The combined speed ratio adds each history's common native wall time once to each solver path, and excludes validation, reporting and queue time. The comparison probes transfer over this parameter grid under the frozen source prescription.
