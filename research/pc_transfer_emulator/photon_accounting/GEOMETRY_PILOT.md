# Neutral hydrogen recovery at fixed photon budget

The geometry candidate reduced mean field error for each of ten new seeds. It
also missed fewer strong neutral cells. The raw primary spectrum and the number
of false islands remain limiting, especially at z = 6.5. Keep the ordered model
as the control until a full L256 comparison is available.

## Paired experiment

We used 2 cMpc cells, 8³ and 16³ cubes, 32 exposures and paths of eight box
lengths. Each forecast used only the source, hydrogen capacity, box geometry,
redshift, path length and model weights. We froze the forecasts at five source
amplitudes before scoring them against a 1536-direction reference. A paired
384-direction calculation defined the stability of neutral islands.

Thirty previously examined fields guided model selection. We reserved 14 new
fields from eight seeds for the late and intermediate epochs, and 28 fields
from two further seeds for a seven-redshift history. The 42 fields share ten
initial conditions and should not be treated as 42 independent realizations.
The table averages fields equally. The high-neutral grid counts are pooled.

| Independent evaluation | Ordered control | Geometry |
| --- | ---: | ---: |
| Mean xHI MAE | 0.007306 | 0.005337 |
| Mean absolute mass fraction error | 0.000328 | 0.000223 |
| Volume and mass means both within 0.001 | 22/42 | 35/42 |
| Strong neutral grids recovered / missed / spurious | 5412 / 187 / 70 | 5474 / 125 / 83 |
| Fields passing both grid precision and recall | 29/42 | 29/42 |
| Stable islands recovered | 128/145 | 129/145 |
| False islands | 3 | 5 |
| Raw primary spectrum within 5% | 24/37 | 24/37 |
| Normalized primary spectrum within 5% | 26/37 | 30/37 |
| Both primary spectra within 5% | 24/37 | 24/37 |
| Both spectra within 5% in every shell | 13/37 | 21/37 |
| Unabsorbed photon inventory within tolerance | 27/42 | 27/42 |
| Photon ledger and source response | 42/42 | 42/42 |
| Matched source placement response | 20/20 | 20/20 |
| Maximum volume step error over 24 adjacent steps, pp | 0.2953 | 0.1121 |
| Maximum mass step error over 24 adjacent steps, pp | 0.0518 | 0.0139 |
| All field checks including source response | 13/42 | 15/42 |

The primary band uses shells with their upper edge at or below half Nyquist.
The spectra describe B = c xHI and B divided by its own mean with the zero
mode removed. Five reference fields meet the one-ULP ionized endpoint test and
are excluded from spectral fractions. They remain in the overall verdict.
Strong neutrality requires xHI > 0.9. The original thresholds for grid,
island, ledger, reserve, power, endpoint and source response are unchanged.
The two new joint passes retain all thirteen previously passing fields.

| Independent z | Fields | Geometry joint passes | Both primary spectra | Main remaining failure |
| --- | ---: | ---: | ---: | --- |
| 20 | 4 | 4 | 4/4 | None |
| 12 | 4 | 4 | 4/4 | None |
| 9 | 4 | 1 | 4/4 | Islands in three fields |
| 8 | 2 | 1 | 2/2 | Islands in one field |
| 7 | 4 | 0 | 4/4 | Grid, island and unabsorbed inventory errors |
| 6.5 | 16 | 1 | 6/15 | Unabsorbed inventory in 13 fields, full spectra in 12 |
| 5 | 4 | 4 | No active shell comparison | Ionized endpoints |
| 3 | 4 | 0 | 0/4 | Residual neutral mass near roundoff |

At z = 6.5 the control passed the primary test on 7/15. The new model gained
one primary pass at z = 9 and lost one at z = 6.5. At z = 3, reference neutral
mass fractions span 1.23e-16 to 1.61e-16 while the prediction is 3.35e-12.
All four fail the literal test. Ratios at that amplitude carry little physical
information. We report the failures without changing the endpoint rule.

The shape of the field cannot fix an arbitrary mean error. With predicted
and reference mean brightness b and t, the normalized power ratio is the
raw ratio multiplied by (t/b)². The smallest attainable maximum of the two
fractional errors is |b²−t²|/(b²+t²) for a positive reference. This bound
exceeds 5% for five independent z = 6.5 fields and all four z = 3 fields.
Closing the ledger to machine precision still allows a wrong division of
photons between absorption and escape plus pending radiation.

On the 30 development fields MAE changed from 0.009778 to 0.007746,
stable recovery from 82 to 87 of 94 and joint passes from 8 to 10.
The two groups combined yield 25/72 joint passes. The independent comparison
above is the appropriate estimate of generalization.

## Training and inference

1. Initialize from the original 18,000-step CNN. Fit 20,000 further steps on
   62 original and 150 additional native trajectories. Use all complete periodic
   training cubes at positive doses with neutral mass above 0.0005. The
   scalar inventory uses all positive doses, including the tail.
2. For fitted logits z and local bound u, predict x = u sigmoid(z + a).
   The scalar a sets the target neutral mass. Backpropagate through this
   constraint by subtracting the component of the logit gradient along
   c x (1 − x/u) that makes the gradient sum zero. A differentiable shell
   objective supplements the grid and cross-entropy losses. The target mass
   comes from labels only in training. Inference uses the learned reserve.
3. Refine a second copy for 2,000 steps on 59 new 1536-direction trajectories.
   At a fixed exposure, use the mean of the two constrained fields minus
   half their pointwise standard deviation times the squared mean. This
   smooth penalty reduces spurious strong neutral predictions where the
   networks disagree. Restore the neutral mass within the local cap.
   The alternative shadow readout is an ablation and is off in this model.
4. Fit the pooled reserve on the original 62 and the 59 new high-order
   trajectories. Condition its turnover width on a fixed CNN probe at
   1.018 photons per H using only high-order examples at supported geometry.
   Require at least five independent active training seeds on each side of
   unity. Only the 8³, z = 6.5 geometry met this condition. Reuse one
   monotone reserve curve for a sweep. Fixed ordered dose knots keep
   neighboring forecasts nested. No solver calls or reference masks enter
   inference.

Eight further source shapes with 130 amplitudes each gave zero grid increases
above 1e-9. Peak relative ledger residual was 1.09e-13. A synthetic 128³
resource check with a 256 cMpc box, z = 6.5 and 0.9 photons per H took
about 173 seconds for all five amplitudes in a single-thread local run and
peaked at 2.67 GiB RSS. It checked bounds, accounting and monotonicity.
The synthetic run supplied no field accuracy measurement.

[Per-field results](ISLAND_GEOMETRY_PILOT.csv) · [Paired summary](ISLAND_GEOMETRY_SUMMARY.json) · [Amplitude sweep](ISLAND_GEOMETRY_STRESS.json)

## L256 validation on Gadi

Run from the repository root in a terminal that can stay open. The controller
only handles metadata and PBS submission. A disconnected controller can
resume with the same command on the same revision. Each worker family starts
with a single probe. The controller polls every ten minutes, with at most
32 outstanding jobs and no PBS dependency chains.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh geometry-candidate
```

Use `geometry-status` in another terminal. Use `geometry-retry` after
inspecting a stopped campaign and fixing its cause. It reconciles active
jobs first and only retries requests with missing receipts. No qdel is
issued. The owner is
`$PC_DISTILLED_ROOT/<revision>/geometry-candidate`, with default root
`/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256`.
Inspect `summary.json`, `geometry_vs_continuous` and `full_release_passed`.
The fitted candidate is `geometry.json`.

The L256 trial trains on actual 128³ training boxes, using four passes
over up to 24 full volumes in the adoption worker. It pairs the native
parent CNN with its refined copy and keeps the Gadi inventory fixed.
The three training seeds cannot support the small-box conditional reserve.
This isolates spatial refinement on the 206 coevals, 103 rising/falling
pairs and 188 adjacent steps. The controlled dense/diffuse experiments
above vary placement at fixed yield. The Gadi trial tests the actual
escape-fraction slopes. A successful PBS exit alone does not imply a
passing model.

## Reproduce the small-box comparison

The following commands are for a compute allocation or a development machine.
The full generation is expensive. The prepare commands can run independently
per case with `--case`. Use one BLAS thread for reproducibility. Model weights
are generated from the registered splits. The CSV carries a digest for each
model and frozen forecast. Forecast digests include timings and can differ
between runs.

```bash
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg=research.pc_transfer_emulator.photon_accounting
work=${WORK:?choose a new run directory}
for group in train extra calibration; do
    python -m "$pkg.island_ordered_pilot" prepare --split "$group" --data "$work/base"
done
python -m "$pkg.island_ordered_pilot" fit --extended --data "$work/base" --output "$work/control"
python -m "$pkg.island_geometry_data" prepare --data "$work/extra"
python -m "$pkg.island_geometry_data" verify --data "$work/extra"
python -m "$pkg.island_geometry_pilot" fit --control "$work/control/continuous.json" \
    --original "$work/base" --extra "$work/extra" --output "$work/paired"
python -m "$pkg.island_geometry_pilot" freeze --output "$work/paired"
for panel in structure endpoints blind epochs confirmation prospective_v2 history_v2; do
    python -m "$pkg.island_distilled_score" prepare --panel "$panel" --references "$work/refs/$panel"
done
python -m "$pkg.island_geometry_pilot" score --output "$work/paired" --references "$work/refs"
python -m "$pkg.island_geometry_pilot" stress --output "$work/paired"
```

The 209 new trajectories cover 71 training seeds. The reference run used a
scratch optimization of the native solver that cached repeated block sums,
skipped zero photon channels and reused equal absorption coefficients. The
repository commands use the stock native solver. Three independent 384-direction
stock replays matched the archived labels exactly. The combined training-array
SHA-256 was `864a32ba04bd89af9fdf3d9034378091a08ade13da4eef2bf85f7b9728a3d06b`.
