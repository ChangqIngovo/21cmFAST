# Escape-fraction slope at equal photon budget

This experiment compares native 21cmFAST ES and the finite-opacity PC solver for escape-fraction slopes −0.5 and +0.5 at the fiducial normalization. It uses the same three initial conditions, 48 redshifts from 20 to 3, 256 cMpc box and 128³ ionization grid as the archived escape-fraction sweep. PC is evaluated directly from the coeval source and density grids.

## Measurements from the existing sweep

Run the interpolation against the archived nine-scenario per-epoch table.

```bash
python3 -m research.pc_transfer_emulator.budget_match.existing /path/to/reports/per_epoch.csv --z 7.5
```

At each seed and redshift, use the measured mean cumulative escaped photon supply of fid_flat as the target. Interpolate volume and mass fractions in mean budget and in log budget between the two nearest bracketing normalizations for each slope. The global fractions are diagnostics of reionization history. They do not determine a spatial auto-spectrum.

## Matched coevals on Gadi

```bash
module load python3/3.12.1
python3 -m research.pc_transfer_emulator.budget_match.submit
python3 -m research.pc_transfer_emulator.budget_match.submit status
```

Twelve PBS jobs each request 32 CPUs, with one seed and 12 redshifts per job. Native generation uses the original single-thread configuration for reproducibility and PC uses 32 threads. The default input directory is `pc_fesc_L256_v1/3c8d57095a5d5da6951b57d057fecd70e36e018b` below the user's 21cmfast_runs. Set PC_BUDGET_PRIOR to override the input and PC_BUDGET_ROOT to override the output. Rerunning the submit command resumes incomplete work.

For each (seed, redshift, slope), multiply POP2_ION by the ratio of fid_flat to original mean source. This sets an effective photon yield for one coeval. Each run keeps the escape-fraction slope and normalization fixed and regenerates stock ES. Each matched source grid must agree with the original grid multiplied by a constant to relative L1 ≤ 1e-5. Its mean budget must match the fid_flat target to relative error ≤ 1e-6. Original and matched grids must share their initial condition and evolved density. Five ES–PC pairs are scored at every seed and redshift (original falling/flat/rising and recalibrated falling/rising).

## Output

The status command prints the location of `reports/summary.json` inside the revision-specific campaign directory.

- `by_redshift.csv` and `per_epoch.csv` give rising minus falling differences in mass- and volume-weighted neutral fraction, for each arm. The latter lists individual seeds.
- `budget_audit.csv` lists total emitted photons, ES-inferred ionized atoms, PC absorption, escaped and unresolved photons, ledger residual, and calibration diagnostics. These inventories use the common mean-cell hydrogen normalization.
- `matched_power.csv` compares the dimensionless shell powers of the real-space field B = xHI × (1 + δ) at volume-averaged xHI of 0.90, 0.75, 0.50, 0.25 and 0.10. It reports PC/ES within a slope and rising/falling within a solver, with separate columns for each bracketing redshift and power. The saturated spin-temperature approximation omits velocity distortions and the redshift-dependent brightness-temperature prefactor. Each method is interpolated separately in xHI. Unbracketed and multiple crossings are marked and zero-denominator ratios are left empty.
- `primary_power.csv` counts shells with ratios below 0.95 and above 1.05, by target, arm and seed, using whole shells below half the axial Nyquist frequency. The full table retains higher-k measurements to Nyquist.
