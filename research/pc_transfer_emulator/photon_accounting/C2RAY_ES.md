# Stock 21cmFAST compared with the L256 C²-Ray pilot

From the research/pc-photon-accounting checkout, submit one independent PBS job.

```bash
PILOT=/g/data/qp00/$USER/21cmfast_runs/pc_c2ray_matched/fbe1124c57_wpox67/results
bash research/pc_transfer_emulator/photon_accounting/run_c2ray_es_gadi.sh submit "$PILOT"
```

The launcher prints the fresh ES directory, the report path and the worker log. The job requests 32 CPUs, 128 GB and up to eight hours on normal. Twelve single-threaded workers regenerate 96 native coevals. PBS has no dependencies, retries or requested mail. Computation runs on the compute node from the submitted Git revision. The existing pilot and photon-budget archive remain read-only.

The default run directory is under `/g/data/qp00/$USER/21cmfast_runs/pc_c2ray_es/`. A complete run writes `results/summary.json` last. To regenerate figures from a completed ES replay, set ES_DIR to the printed absolute directory ending in /es and use the same pilot.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_c2ray_es_gadi.sh plot "$PILOT" "$ES_DIR"
```

## What is held fixed

The stock excursion-set solver runs with seed 107031, 384³ initial conditions, 128³ output, 256 cMpc and 48 epochs from redshift 20 to 3 for each escape-fraction slope (−0.5 and +0.5). The [native template](../native_replay/native_template.json) and per-epoch POP2_ION values are the same as in the [matched archive](../budget_match/README.md). These independent coevals reproduce the source inputs for the pilot. Checks bind the initial density, runtime, source, density and ES neutral fractions to the original receipts. The analysis verifies the actual coarse source arrays and the reference gas against the [pilot](C2RAY_MATCHED.md).

The two calculations use different gas histories. ES evolves the density, with CELL_RECOMB off and RECOMB_MODEL set to none. C²-Ray uses the overdensity at z = 8 with proper dilution and evolves H and He chemistry and temperature. It receives rates reconstructed from the matched inventories. A single seed and this resolution cannot isolate the effects of recombination, transport and source history. The report preserves the failed pilot ledger flags. Completing the comparison does not certify the teacher.

## Measurements

The 11 pages of `results/comparison.pdf` are also published as individual PNGs.

- `history.png` shows volume neutral fraction, global brightness and the signed rising minus falling differences. `history.csv` includes the mass fraction and RMS. Both models use the [optically thin, saturated spin-temperature expression](https://21cmfast.readthedocs.io/en/stable/tutorials/redshift_space_distortions.html) in real space, without velocity distortions. Brightness in mK equals 27 (Ωb h² / 0.023) sqrt[(1+z) 0.15 / (10 Ωm h²)] times xHI (1+δ). The high-redshift curve assumes saturated heating throughout.
- `xHI_*.png` and `Tb_*.png` show both slopes and RT minus ES on the same 16³ mesh at volume-averaged neutral fractions 0.8, 0.5 and 0.3. Volume-average xHI, density and neutral mass separately over 8³ blocks. This preserves the native global brightness even when gas density and neutral fraction covary. Use index 8 along axis 2 throughout. Interpolate each solver and arm linearly in volume neutral fraction with its own adjacent endpoints. Ambiguous or missing crossings stop analysis. `matches.csv` records brackets, weights and redshifts. `matched_fields.npz` retains the 3D interpolated maps. These maps approximate intermediate stages and can smooth fronts.
- `mfp_survival.png` and `mfp_distribution.png` give geometric free paths within H II (xHI < 0.5) and H I (xHI ≥ 0.5). Use 32,768 paired isotropic directions per nonempty phase from uniform points in that phase, traversing grid faces with periodic boundaries until first exit. Cap paths at 256 cMpc. `mfp.json` and `mfp_summary.csv` also include strong neutral cores (xHI > 0.9), both unblended endpoints, censored fractions and the restricted mean E[min(R,256 cMpc)]. Conditional distributions are undefined for empty phases. These are geometric lengths, independent of the radiation opacity. The shaded region below 16 cMpc depends on the grid.
- `power_21cm.png` gives the spherically averaged 21-cm power and rising/falling ratio. `power_history.csv` and `power_matched.csv` provide P in mK² cMpc³ and k³P/(2π²) in mK². Subtract the box mean, count both Fourier partners and use P = V mean(|FFT|²)/N⁶ for N cells per axis. Use shells of width 2π/L through the axial Nyquist frequency (0.19635 cMpc⁻¹). Only three whole shells lie below half Nyquist. The figure interpolates powers between coevals. The CSV separately records power from the interpolated maps to diagnose smoothing. The plot omits ratios with falling power at or below 10⁻¹² of the peak in that panel and solver.
- `clumping_recombination.png` shows full-volume resolved C(q) = ⟨q²⟩/⟨q⟩² for gas and ionized hydrogen. The latter includes patchiness. A zero mean leaves C undefined. Neither statistic is the imposed C²-Ray subgrid multiplier of one. For both fields compute a common pure-H estimate per H atom, αB ⟨nHII²⟩/⟨nH⟩ at 10⁴ K with αB = 2.59 × 10⁻¹³ cm³/s, using proper endpoint densities on the common grid. This post-processing estimate has no effect on ionization. ES native recombination columns are empty. The last panel accumulates the [native totrec diagnostic](https://github.com/garrelt/C2-Ray3Dm1D_Helium/blob/a363656ff1c3b4b4c7334f398578d8c469154515/code/files_for_3D/photonstatistics.f90#L156-L205) per H + He nucleus. It uses global coefficients for H II and 0.04 of the He II term. The separate recomions count stays in the CSV.
- `resolution_*.png` and `native_es_slices.npz` compare native plane 68, the mean of planes 64 through 71 and the corresponding 16³ map. Fine-scale comparison with RT requires a higher-resolution RT run.

## Validation

```bash
python -m pytest -q research/pc_transfer_emulator/photon_accounting/test_c2ray_es_*.py
```

The local tests use mock native executables, synthetic spatial fields and mock PBS submission. They exercise the physical units, archived inputs, field checks, crossing rules, geometric paths, Fourier spectra and figure export. The real coeval replay requires the archived Gadi runtime and fields.
