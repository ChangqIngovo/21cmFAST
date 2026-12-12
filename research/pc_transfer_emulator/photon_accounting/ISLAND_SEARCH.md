# Neutral hydrogen after spatial and photon inventory calibration

**The selected pilot passes 21 of 54 independent coevals.** The previous
model passes four. The gain is largest for the positions of neutral islands.
The remaining failures concentrate in the unabsorbed photon inventory
and the power spectrum. The pilot does not pass the release criteria.

## What changed

The response model receives the native source and hydrogen counts. Let
E be the ratio of total emission to hydrogen and R the predicted number of
unabsorbed photons per hydrogen. The mass-weighted neutral fraction is
M = 1 − E + R. An exactly balanced ledger can still give the wrong R.

The new spatial encoder pools the maximum activation threshold along
each of 1536 fixed directional stencils. Its 18 iterations expand the
neighbourhood from one to 35 offsets. The final features use up to 76 offsets
in six distance bands with periodic indexing. The encoder depends on the
normalized source and density. It can reuse thresholds when only source
amplitude changes. Teacher xHI, pulse histories and measured R are excluded
from inference.

The selected model, `broad__net0`, adds two fitted corrections to the
previous emulator.

* The spatial residual uses 66 features, two 48-unit SiLU hidden layers and
  a linear output (5617 parameters in this readout). AdamW takes 4000 steps
  with batches of 512 active cells, seed 71250 and a cosine learning rate
  from 0.0025 to 0.0002. The loss is a smooth absolute error with scale
  0.0025 and weight 1 + exp(−((xHI_true − 0.9)/0.08)²). A common shift in
  log odds matches M within local bounds. The ordered decoder enforces
  the response to increasing emission.
* A learned inventory uses activation features and a ridge correction to
  the log ratio of measured to estimated R. The latter fits 18 descriptors
  and their quadratic products (189 columns, ridge 10, E ≤ 1.009). Its
  contribution rises from zero at E = 0.78 and falls to zero by E = 0.99.
  This calibration applies to the 8³, 16 cMpc, z = 6.5 geometry. Other
  geometries retain the underlying inventory fit.

The data pool for inventory training grew from 320 to 392 coevals. The
72 new trajectories span 12 initial conditions (ICs), two source
placements and three energies per IC. A check **before** including these
labels in training reduced mass MAE from 0.000366 to 0.000084 and increased
reserve passes from 33 to 51 of 72 for the activation fit compared with
the previous inverse fit. See [the transfer records](ISLAND_ACTIVATION_TRANSFER.csv).
The selected spatial readout uses 347 eligible examples from 98 training
ICs. The spatial and scalar training sets overlap.

## Search and selection

These stages used different objectives and evaluation costs. The counts
cannot be added to obtain a number of independently validated models.

| Stage | Scope | Evidence |
| --- | --- | --- |
| Fixed mixtures | 63,909 sparse mixtures of 27 frozen forecasts at weight increments of 0.125. The best in-sample joint count was 44/180. The grouped six-fold result was 43/180. | [Mixtures](ISLAND_SIMPLEX_REPORT.json) |
| Message passing | 28 recipes spanning pooled, straight and axial messages, depth, width, initialization, learning schedule, terminal sampling, Fourier and neutral losses. Additional screens varied gain, protection and topology. | [Graph](ISLAND_GRAPH_SCORES.csv), [gain](ISLAND_GRAPH_GUARD.csv), [topology](ISLAND_GRAPH_TOPOLOGY.csv) |
| Inventory | 2304 combinations of scalar kernel parameters and targets. These scores test necessary conditions on the mass and reserve. | [Scalar search](ISLAND_TAIL_SEARCH.csv) |
| Exposure readouts | 28 training runs on sets of 145, 347, 381 and 453 examples. Widths 48–96, 4000–10000 updates, initial rates 0.001–0.0035 and additional neutral weights 0–6. The fast screen uses single-dose proposals on 165 active cases. | [Readout screen](ISLAND_EXPOSURE_SCORES.csv) |
| Ordered forecasts | 13 configurations including the control, each at five source amplitudes on 180 coevals from 79 ICs. Earlier evaluation panels now count as development. | [Development results](ISLAND_SEARCH_MODELS.csv), [locked selection](ISLAND_SEARCH_SELECTION.json) |

Candidates must reduce mean field MAE and preserve the previous model's
aggregate gate counts, mass MAE, false and missed grid counts, stable
island recovery, false islands and paired source response. The ledger and
monotonicity checks also apply. Eligible models are ranked by joint passes,
primary passes, all-shell passes and finally MAE. The control passes 41/180.
The topology correction alone passes 46, the exposure readout with the
earlier plane inventory passes 71, and the selected combination passes 98.
The larger `cubic__all11` has a lower MAE (0.000696 versus 0.000789) and
97 joint passes. The one-case ranking difference gives little evidence
for a unique optimum.

## Independent test

The final panel contains 28 fresh ICs at z = 6.4–9. The 26 pairs of
dense and diffuse source placements use 8³ grids. Two additional fields
use 16³. All cells span 2 cMpc. The matched teacher uses 32 pulses over
eight periods, with 384 and 1536 directions for the stability comparison.
Both models' forecasts at 0.999, 0.99999, 1, 1.00001 and 1.001 times the
native emission were frozen before scoring any final label. No further
selection used this panel.

| Metric | Previous | Selected |
| --- | ---: | ---: |
| Mean absolute xHI error | 0.005940 | 0.000959 |
| Mean absolute neutral mass fraction error | 0.000336 | 0.000177 |
| Grid TP / FN / FP | 2118 / 134 / 84 | 2229 / 23 / 35 |
| Recovered stable islands | 160/169 | 168/169 |
| Recovered singletons | 100/106 | 106/106 |
| Recovered islands of 2–7 cells | 39/42 | 41/42 |
| Recovered islands of ≥8 cells | 21/21 | 21/21 |
| False islands | 9 | 1 |
| Grid precision and recall ≥95% | 35/54 | 50/54 |
| Island gate | 43/54 | 52/54 |
| Primary raw / normalized power, separately | 32 / 41 | 42 / 49 |
| Both primary spectra within 5% | 31/54 | 42/54 |
| Both spectra within 5% over all shells | 24/54 | 37/54 |
| Reserve | 21/54 | 37/54 |
| Volume and mass means | 45/54 | 50/54 |
| Endpoint, ledger and dose response, each | 54/54 | 54/54 |
| Joint passes | 4/54 | 21/54 |
| Paired placement responses | 26/26 | 26/26 |
| Maximum placement error (percentage points) | 0.261 | 0.116 |

[Per-field scores](ISLAND_SEARCH_HELDOUT.csv) and [summary with uncertainty](ISLAND_SEARCH_SUMMARY.json)
include the failures. Resampling 28 ICs with both arms together 10,000
times gives a 95% percentile interval of +18.9 to +44.6 percentage points
for the change in joint pass rate (+31.5 points). The mean MAE difference
is −0.00498 [−0.00629, −0.00373]. These intervals describe the sampled
small boxes. The placement experiment does not measure the physical
escape-fraction slope in the L256 simulations.

Strong cells have xHI > 0.9. Islands are periodic six-neighbour components.
A stable island matches across angular orders at IoU > 0.5. Recovery
requires the same match to the fine reference. A false island has no overlap
with the fine mask. Each field requires ≥95% stable recovery and zero false
islands. The missed 2–7 cell object occurs in IC 125907459. The spurious
singleton occurs in IC 125907363. Both 16³ fields fail the reserve check.

Both mean errors must be ≤0.001, and the reserve tolerance per H is
max(0.05 R_true, 10⁻⁷). The maximum relative ledger residual is
2.47 × 10⁻¹⁶. An additional sweep of 130 intensities on each of eight
trajectories produced no local increases above 10⁻⁹ and no bound violations.
The largest ledger residual there was 1.09 × 10⁻¹³.

## Why 33 fields still fail

Seventeen fields fail the all-shell power check and 17 fail the reserve
check, with overlap. The primary range includes complete shells below
half the Nyquist frequency. The power tests use B = xHI × hydrogen count
and its mean-normalized counterpart. They do not include spin temperature
or velocity effects.

For positive model and reference neutral masses M and T, the normalized
power ratio is the raw ratio times (T/M)². Minimizing the larger of the
two absolute fractional errors over all possible positive raw ratios gives
|M² − T²| / (M² + T²). Eight fields already exceed 5% by this lower bound.
Changing spatial weights alone cannot fix those fields. At z = 6.5 with
E > 1 on 8³ grids the primary pass count increased from 0/14 to 6/14.
In the diffuse IC 125907299 at E = 1.020, T ≈ 1.13 × 10⁻¹⁶ and
M ≈ 4.03 × 10⁻¹². Relative power is poorly conditioned there. All measurable
shells retain the original tolerance, with the existing machine-roundoff
endpoint convention.

Median time to the first prediction went from 0.289 to 1.244 seconds on
8³ and 0.749 to 9.882 seconds on 16³. Amortized over five amplitudes,
the selected model took 0.250 and 1.977 seconds per amplitude respectively.
The 16³ timing uses only two cases. L256 accuracy and throughput remain
unmeasured. [The Gadi procedure](GADI_SEARCH.md) separates the training
transfer test from the independent graph campaign.

## Replay

Run on compute resources from the repository root with the previous signed
training directories and development references under `$W`. The previous
release directory must contain `response.json`, `extended.json` and
`guard_extended_inverse_tail.json`. The repository contains training code
and metrics. Fitted weights and reference cubes stay in the run directories.
The pilot used Python 3.12, CPU PyTorch 2.8, NumPy, SciPy and a C++17
compiler. The NumPy Gadi readout requires no PyTorch installation.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg=research.pc_transfer_emulator.photon_accounting
python -m "$pkg.island_geometry_data" prepare --split tail7 --data "$W/tail7" --threads 4
python -m "$pkg.island_geometry_data" verify --split tail7 --data "$W/tail7"
python -m "$pkg.island_distilled_score" prepare --panel final_v7 --references "$W/refs/final_v7" --threads 4
python -m "$pkg.island_search_fit" "$W/release6" "$W" "$W/replay7"
mapfile -t models < <(python -c "from $pkg.island_search_fit import NAMES; print(*NAMES,sep='\\n')")
for action in dev lock; do
    python -m "$pkg.island_search_pilot" "$action" "$W/replay7" "$W/refs" "${models[@]}" --workers 4
done
python -m "$pkg.island_search_pilot" heldout "$W/replay7" "$W/refs" --workers 4
python -m "$pkg.island_search_pilot" stress "$W/replay7" "$W/refs"
~~~

A refit of the chosen readout from the cached training features reproduced
the saved parameters. Recomputing the horizon fit changed coefficients by
at most 6.15 × 10⁻¹⁵. The replay writes fresh receipts and timing records.
