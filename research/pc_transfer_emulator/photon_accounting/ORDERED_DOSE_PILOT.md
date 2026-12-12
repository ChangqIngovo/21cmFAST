# Ordered neural model for the neutral hydrogen field

The candidate remains experimental. The [paired scores](ISLAND_ORDERED_PILOT.csv) cover 30 controlled fields with 13 distinct evaluation seeds. The 8³ and 16³ cubes have 2 cMpc cells. The test uses 32 exposures, a maximum path of eight box lengths, a 1536-direction reference and a 384-direction angular check. The dense and diffuse arms vary source placement at fixed yield. The Gadi study separately measures the response to the rising and falling escape-fraction laws.

## Results

Both models used the same CNN and unabsorbed photon model within each paired experiment. The extended fit used 62 native trajectories from 31 seeds with 620 labelled exposure states for the CNN and inventory. Five other trajectories from three seeds supplied the spectral calibration. The residual MLP reached its 40-epoch cap. The code keeps all 30 evaluation fields out of training and calibration. Structure and endpoint cases guided development. The blind and epoch panels exposed failures before the training expansion. Only the six confirmation cases were reserved for the last comparison.

| Extended fit | Legacy trajectory | Ordered candidate |
| --- | ---: | ---: |
| Correct source response | 18/30 | 30/30 |
| Cells reversing in the five-point sweep | 426 | 0 |
| Mean of per-field xHI MAEs | 0.009793 | 0.009778 |
| Neutral grid TP / FP / FN | 2279 / 71 / 177 | 2279 / 64 / 177 |
| Stable islands recovered | 85/94 | 82/94 |
| False islands | 5 | 3 |
| Fields meeting global mean tolerances | 19/30 | 18/30 |
| Fields meeting unabsorbed-photon tolerance | 16/30 | 16/30 |
| Joint primary spectra within 5% | 14/26 | 15/26 |
| Correct endpoint classification | 30/30 | 30/30 |
| Matched source-placement differences within tolerance | 14/14 | 14/14 |
| All field checks including source response | 6/30 | 8/30 |
| All checks on confirmation fields | 0/6 | 1/6 |

Four matched ionized endpoints have no useful relative spectrum. They remain in the endpoint and full-field tests. The primary test uses every populated shell whose upper edge lies at or below half Nyquist. It has one shell for 8³ and three for 16³. The full-field decision retains the more demanding all-shell test. The 384-direction control itself passes the joint primary check on 17 of 26 measurable fields. For the ordered fit, both spectra pass on 15 of 20 fields with reference mass-weighted xHI at least 0.01 and zero of six measurable fields below that value. This split diagnoses the errors and leaves every acceptance criterion unchanged.

At 1.016 photons per H, seed 118903073 has reference mass fractions 0.0028833 and 5.5811e-8. The paired models predict 1.9546e-5 and 1.6155e-5. The reserve calculation fails to distinguish the two source distributions near completion. The earlier 31-trajectory fit also passed 15 of 26 joint primary tests. Adding the endpoint data alone did not resolve this failure.

For a raw power ratio q, predicted mean neutral density b and true mean t, the normalized ratio is q(t/b)². The best attainable maximum of the two relative errors at fixed mass is |b² − t²|/(b² + t²). Six measurable fields already exceed 5% at this lower bound. No correction that keeps their predicted mass fixed can pass the two tests. Four of the other five primary failures also exceed 5% in the normalized spectrum. One misses only the raw spectrum. The CSV includes both spectra, this bound and individual failures.

## Prediction

The frozen emulator consumes source, hydrogen capacity and geometry. A shared four-stage residual network receives continuous confidence features centred on xHI = 0.9. The sampler reserves training space for missed and false neutral grids and large errors. The recurrent update relaxes the earlier neutral cap by the required mass shortfall. The fit damps the angular residual to 80% and calibrates the raw and normalized spectra jointly on disjoint seeds.

At inference a binary tree bounds each neural proposal by already predicted lower- and higher-dose fields. Knots lie on a fixed photon-per-H grid with spacing 1/128 over the inventory head's resolved range. Interpolation uses the predicted neutral mass. Each query enforces local absorption and mass balance. A sweep can reuse neural proposals and holds no reference transport state. The late predictions require several neural evaluations per field. The separate single-query rerun on all 150 source amplitudes agreed with the shared sweep to 7.3e-15 in xHI. No reversal exceeded 1e-9. The maximum relative photon residual was below 8e-16. These checks establish performance on the sampled amplitudes only.

## Reproduce the small-box experiment

Use a compute allocation with the native solver toolchain and scientific Python environment. The pilot used a scratch build that cached unchanged transport blocks for part of the reference generation. Five side-by-side checks, including a 16³ trajectory, matched the original kernel bit for bit. The commands use the original solver. All model evaluation uses the same native ledger and checkpoint verification. Training results can vary with the optimizer backend. Archive checksums include measured runtimes.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prefix=research.pc_transfer_emulator.photon_accounting
pilot=$prefix.island_ordered_pilot
root=$PWD/ordered-pilot
for split in train extra calibration
do
    python -m "$pilot" prepare --data "$root/data" --split "$split"
done
python -m "$pilot" fit --data "$root/data" --output "$root/paired" --extended
python -m "$pilot" freeze --output "$root/paired"
for panel in structure endpoints blind epochs confirmation
do
    python -m "$prefix.island_distilled_score" prepare --panel "$panel" --references "$root/refs/$panel"
done
python -m "$pilot" score --references "$root/refs" --output "$root/paired"
python -m "$pilot" export --output "$root/paired" > "$root/paired.csv"
```

Use an empty output directory for a new fit. The forecast and reference steps support per-panel parallel work. Pass a case from the split's list to prepare a single trajectory. For the unextended fit omit the extra split and the extended flag.

## Test on Gadi

From a persistent Gadi session run the following in the repository.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh spatial-candidate
```

The foreground controller reads metadata and submits PBS jobs. It tests one job per family before expanding, limits outstanding workers to 32 and checks receipt availability and successful exits between waves. It uses no dependency graph or cancellation. Repeating the command in the same checkout after disconnect resumes its recorded state. A failed or unverified exit stops submission and records its log in recovery_state.json. Use spatial-candidate-status from another terminal for a snapshot.

This is a separate L256 training and validation run. It reuses compatible native inputs, CNN weights and trajectory receipts, refits the inventory with training-only anchors at z = 6.4 and 6.3, and fits both readouts. These extra anchors require six native series workers and eight transport jobs by default. Missing reference fields can require additional transport. Keep the previous campaign directory intact.

The default output is `/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<commit>/spatial-candidate/`. The trained candidate is train/continuous.json. The report summary.json includes paired scores, the power lower bound, slope errors, adjacent history changes, angular comparisons in the underlying score files and timing. Check full_release_passed for the scientific decision and inspect the separate wall-time comparisons. Full coverage requires 206 coevals, 103 slope pairs and 188 adjacent steps across 48 epochs from z = 20 to 3. The pilot supplies no measurement of the L256 outcome.
