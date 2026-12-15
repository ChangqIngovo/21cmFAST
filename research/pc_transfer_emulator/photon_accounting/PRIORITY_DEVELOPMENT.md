# Neutral island emulator development log

All measurements use strict xHI > 0.9, 6-connected periodic islands,
per-field stable recovery of at least 95%, zero false islands, and the
existing 5% raw and normalized primary power limits. The overlap rule is
IoU > 0.5. One field failing a required check fails the panel. Keep the
small-box controls separate from the L256 validation.

## 2026-12-14 · 01 · Frozen topology results

The supplied Gadi reports at `115260cf` cover three paired ICs at z=6.5,
8L and 32 exposures. Both models passed power and reserve in all six
fields, and the three response pairs passed. Both failed the island
criterion on every field.

| Readout | MAE | Missed | False | Stable falling | Stable rising | Rising grid errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary38 | 0.00112910 | 270 | 242 | 4618/4759 | 244/279 | 5576 |
| supportDual | 0.00112922 | 247 | 254 | 4632/4759 | 244/279 | 5605 |

Of the 501 missed or false islands for supportDual, 493 contain just one
grid. It corrected 324 grid classifications but introduced 308 others.
The 14 additional stable matches all come from falling. In 107097 rising,
all five models recover 97 of 113 stable islands. Local adjustments near
the threshold have limited leverage here.

## 2026-12-14 · 02 · Arrival ordering and weaker donors

**Hypothesis.** A continuous onset pools all incident directions. Within
one of 32 exposure intervals, the order in which directions arrive can
change which prefixes still contribute downstream. Test a scalar effective
start per prefix on the same fixed graph. Binary search identifies the
interval where local capacity runs out. Geometric exit ranks determine
which channels contribute first and equal ranks share proportionally.
The approximation freezes graph membership and assumes opaque absorption.
An input-only projection restores the parent reserve and local upper bounds.
No teacher map, reference mean or label enters prediction.

**Ablations.** Retain donors with source/capacity above 0.20 or 0.03.
Each Net uses two 24-unit SiLU layers and 1800 AdamW updates, with
fold-specific scaling, a smooth absolute loss and a bounded correction.
priority20Net uses only the first view. priorityNet also uses the weak
view. priorityGuard adds the inherited 1.5% power guard relative to the
continuous same-budget anchor. All variants still face the 5% teacher test.

**Synthetic design.** Periodic 64 cMpc, 32³, z=6.5, two source
concentrations. The concentration labels in reports are placeholders and
carry no physical escape-fraction slope. Training ICs 16–19 have yield
0.9551535. ICs 120–124 form a development panel and 125–131 the first
confirmation panel. Yields cycle over 0.92, 0.9551535 and 0.98. The
reference here is the approximate sparse solver, 384 directions for the
target and 96 for stability. Both arms of every test IC stay out of training.

| Development, 10 fields | MAE | Grid errors | abs error > 0.1 | Missed | False | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supportDual | 0.00132999 | 348 | 198 | 10 | 13 | 1 |
| priority20 | 0.00047223 | 143 | 1 | 4 | 6 | 3 |
| priority20Net | 0.00045776 | 134 | 1 | 4 | 5 | 4 |
| priority03 | 0.00031280 | 103 | 1 | 3 | 4 | 4 |
| priorityNet | 0.00030530 | 96 | 1 | 3 | 3 | 5 |
| priorityGuard | 0.00031702 | 103 | 1 | 3 | 4 | 4 |

| Confirmation, 14 fields | MAE | Grid errors | abs error > 0.1 | Missed | False | Worst raw / normalized PS (%) | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary38 | 0.00118649 | 432 | 306 | 13 | 13 | 3.06 / 3.58 | 119/126 | 3 |
| supportDual | 0.00118323 | 418 | 307 | 9 | 10 | 2.93 / 3.47 | 119/126 | 3 |
| priority20 | 0.00037308 | 133 | 0 | 6 | 2 | 0.99 / 0.81 | 120/126 | 7 |
| priority20Net | 0.00036046 | 120 | 0 | 7 | 3 | 0.96 / 0.92 | 121/126 | 7 |
| priority03 | 0.00025065 | 113 | 1 | 4 | 9 | 0.99 / 0.84 | 122/126 | 6 |
| priorityNet | 0.00024435 | 103 | 1 | 4 | 7 | 1.00 / 0.83 | 123/126 | 6 |
| priorityGuard | 0.00031729 | 127 | 11 | 4 | 7 | 0.93 / 1.13 | 121/126 | 5 |

The best MAE and best false-island count occur in different variants.
All seven share 10/14 passing reserves. The extra guard increased the count
of large grid errors from one to eleven. Retain both donor cuts and test
the inventory independently. ICs 125–131 become diagnostics for subsequent
development.

**Cost.** Warm one-thread encoding, ICs 121 and 122 in both arms, seconds
per field including descriptor assembly. Original ordered 1.09–1.45,
priority20 2.03–2.85, additional priority03 4.40–8.37 in isolation.
The two-view model costs more. These measurements exclude training,
inference readouts and reference solves. They do not predict Gadi wall time.

To reproduce this panel on a local compute host, run from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m research.pc_transfer_emulator.photon_accounting.island_priority_control priority_controls --workers 4
```

## 2026-12-14 · 03 · Adaptive inventory and isolated-grid agreement

Train the same supervised readouts on ICs 16–19. Let J be the terminal
escape rate and J0 its median in the training fold. Blend the calibrated
rate reserve with the mass implied by the unprojected priority20 field,
using weight 0.1 + 0.9 J/(J+J0) on the latter for J > 0. Use zero weight
for J = 0. Bound the result by the feasible global inventory. Test this
with one view (adaptive20) and two (adaptiveNet). This is an empirical
calibration of an imperfect proxy. A small projected residual alone
does not establish that the predicted reserve is correct.

The first 24 fields now constitute development data. The median-rate
blend, a minimax training fit and a square-root rate blend all passed
24/24 reserve checks. The median-rate blend had the smallest worst power
error on the second group. To reduce false singletons, use the lower of
the adaptiveNet proposal and raw priority20 in a smooth window around
0.9, attenuated by the strongest neighbouring face. The maximum decrement
before projection is 0.02. We tested a mean, asymmetric weights and two
lower envelopes. The raw priority20 envelope gave the fewest false islands
on these fields. This mode is called consensus. No binary mask is edited.

| Development ICs 120–131 | MAE | Grid errors | Missed | False | Reserve | All field checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| priorityNet | 0.00026975 | 199 | 7 | 10 | 19/24 | 11/24 |
| adaptive20 | 0.00039978 | 251 | 8 | 9 | 24/24 | 12/24 |
| adaptiveNet | 0.00026393 | 198 | 6 | 12 | 24/24 | 11/24 |
| consensus | 0.00026402 | 193 | 8 | 4 | 24/24 | 17/24 |

The next panel is fixed at ICs 140–151 using the same three yields and
both arms. Append `--external-start 140 --external-count 12` to the
reproduction command. Compare all ten readouts using the original criteria.

## 2026-12-14 · 04 · Independent reserve and agreement check

Lock `d240a81b`, ICs 140–151, 24 fields. None entered the fit. These
numbers come from the same sparse reference protocol as the previous
section. Power and response checks passed for all models.

| Model | MAE | Grid errors | Missed | False | Stable | Worst PS, raw / normalized (%) | Reserve | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| supportDual | 0.00127286 | 800 | 30 | 31 | 233/239 | 4.00 / 4.80 | 17 | 5 |
| priorityNet | 0.00026207 | 174 | 8 | 4 | 236/239 | 1.04 / 0.66 | 17 | 16 |
| adaptiveNet | 0.00025374 | 171 | 7 | 4 | 235/239 | 0.43 / 0.36 | 22 | 19 |
| consensus | 0.00025396 | 178 | 10 | 4 | 235/239 | 0.43 / 0.37 | 22 | 19 |

Consensus added three misses at the same false count. Prefer adaptiveNet
for this comparison. Its object failures were IC 142 high concentration
and 143, 145, 149 low concentration. The reserve estimate failed on
146 and 149 low concentration, both at yield 0.92. IC 149 has only
about 1.9e-6 reserve per H. The tolerance is max(5% of reserve, 1e-7 per H).
A mass projection can satisfy conservation even if this estimate fails.

## 2026-12-14 · 05 · Finite absorption near the activation interval

Compare two alternatives to the opaque 3% branch. On development ICs
120–124, the unprojected opaque proposals made 107 grid errors. Removing
the donor cutoff gave 94. Keeping the 3% cutoff and smoothing the
activation interval with finite absorption gave 83. These are separate
ablations. Neither uses the reference solution during inference.

For cumulative fluence Q, remaining capacity D and effective depth k,
use A = min(Q,D) − log(1 + exp(−k |Q−D|) [1 − exp(−k min(Q,D))])/k.
Pool the pre-interval and post-interval contributions, and apportion
each incremental A to the incident rank group inside the crossing
interval. The graph and terminal clipping remain approximate. k = 110
is an effective pooled coefficient for this experiment, not a measurement
of the distribution of chord lengths. Fit the same bounded residual to
this view for finiteNet. finiteVote adds the singleton agreement test.
A single finiteNet inference needs the 20% opaque and 3% finite views.
The full comparison computes a third 3% opaque view for the controls.

| Diagnostic panel | Readout | MAE | Grid errors | Missed | False | Stable | Fields passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120–131 | finiteNet | 0.00022560 | 158 | 5 | 9 | 227/230 | 14/24 |
| 120–131 | finiteVote | 0.00022576 | 157 | 9 | 4 | 227/230 | 18/24 |
| 140–151 | finiteNet | 0.00021633 | 144 | 6 | 1 | 236/239 | 21/24 |
| 140–151 | finiteVote | 0.00021662 | 150 | 10 | 1 | 236/239 | 21/24 |

Both panels have now informed development. Freeze these variants for
ICs 170–181, with both arms and three yields. Use the control command
with `--external-start 170 --external-count 12`. No L256 performance
claim follows from synthetic tests.

### Cross-check of the sparse labels against native transport

For IC 160 take the central 16³ grids of each synthetic arm, renormalize
capacity to unit mean and yield to 0.9551535, then use a 32 cMpc box.
Compare the two 384-direction references and the frozen `d240a81b`
readouts with identical source fields, 32 exposures and 8L. The sparse
labels had MAE 0.00001230 and zero grid disagreements with the native
reference. The baseline had MAE 0.00136043 and nine grid disagreements.
adaptiveNet reached MAE 0.00029262, two grid disagreements and worst raw
and normalized power errors of 0.310% and 0.373%. The five native islands
all had overlapping predictions for both models. The small number of
objects and the common initial condition limit this test. It measures
the two synthetic concentrations, with no halo-mass law.

## 2026-12-14 · 06 · Separate the escape flux from the residual mass

The inventory implied by the unprojected field includes photons stranded
on the frozen graph. They can be comparable to the inferred escape when
the true reserve is small. Count the yield leaving the 8L domain instead,
summing rate × (1 − effective start) once per departing prefix. Record
this estimate and the pre-projection discrepancy separately. exitNet and
exitVote project the corresponding finite proposals to this inventory
from the 20% opaque view. The calibrated-inventory and fixed-inventory
controls remain available. None of the three inventories uses the target.

For the 24 fields in ICs 140–151, both earlier reserve failures now pass.
The signed errors on low-concentration 146 and 149 change from −7.63%
and +10.30% to −1.13% and +3.28% of the reference, respectively. IC 149
uses the absolute reserve tolerance. Across ICs 120–151 in the two panels,
the two exit models pass all 48 reserve checks. This result covers the
seen diagnostics only.

| Panel | Readout | MAE | Missed | False | Worst PS, raw / normalized (%) | Fields passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 120–131 | exitNet | 0.00022539 | 5 | 9 | 0.30 / 0.31 | 14/24 |
| 120–131 | exitVote | 0.00022552 | 10 | 4 | 0.31 / 0.30 | 18/24 |
| 140–151 | exitNet | 0.00021679 | 8 | 1 | 0.49 / 0.32 | 22/24 |
| 140–151 | exitVote | 0.00021705 | 12 | 1 | 0.49 / 0.33 | 22/24 |

The 140–151 exitNet failures are in the object criterion. Its smallest
per-field stable recovery is only 2/3. MAE, grid precision and power
therefore do not suffice for release. Test the two new readouts on
the still unseen ICs 170–181 without selecting the better mode per field.

## 2026-12-14 · 07 · Small native reference panel

Take the central 16³ crop for IC 160 and central 8³ crops for ICs 161
and 162, both arms in each case. Renormalize the crops to yields
0.9551535, 0.92 and 0.98, respectively. The same weights trained on
ICs 16–19 are used for all six predictions. All six native references
have 384 directions, eight box lengths and 32 doses. MAE is the
arithmetic mean of the six field MAEs. The sample contains 10,240 grids,
302 strong neutral grids and 16 reference islands.

| Mode | MAE | Grid errors | Islands matched (IoU > 0.5) | Worst raw / normalized PS (%) | Reserve checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| boundary38 | 0.00125984 | 11 | 12/16 | 1.319 / 1.251 | 5/6 |
| consensus | 0.00039155 | 3 | 16/16 | 0.537 / 0.832 | 6/6 |
| finiteNet | 0.00029941 | 4 | 15/16 | 0.623 / 0.698 | 6/6 |
| exitNet | 0.00030228 | 4 | 15/16 | 0.726 / 0.836 | 6/6 |

All four have zero missed and zero false islands by the zero-overlap
definition. Partial matches still matter. A 96-direction reference is
absent from this check, so it cannot establish stable-island recovery.
The sparse solver differs from native by MAE 0.00001944 with zero
threshold disagreements. The selected crops are a small validation of
reference fidelity. They do not sample the L256 population.

Use the full synthetic control fit for this check. The following command
assumes the earlier control run created `priority_controls/control_model.json`.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m research.pc_transfer_emulator.photon_accounting.island_priority_native \
priority_controls/control_model.json priority_native --workers 2
```

### Separate 16³ retraining screen

Run the local pilot command in [the validation guide](NEUTRAL_FIELD_VALIDATION.md).
A new fit on the 16³ crops of ICs 16–19 uses 300 updates per neural
readout. Its six sparse test fields are ICs 190–192, two arms per IC.
This changes both the training geometry and the number of updates.
It does not isolate the effect of shortening training.

| Model | Grid errors | Stable | Missed | False | Worst PS, raw / normalized (%) | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary38 | 27 | 22/24 | 1 | 3 | 1.52 / 2.41 | 2/6 |
| supportDual | 26 | 22/24 | 1 | 2 | 1.47 / 2.36 | 2/6 |
| finiteNet | 1 | 24/24 | 0 | 0 | 0.62 / 0.46 | 6/6 |
| exitNet | 1 | 24/24 | 0 | 0 | 0.52 / 0.51 | 6/6 |

exitNet had MAE 0.00026308 and maximum relative photon residual
1.13e-16. All three synthetic response pairs passed for these four
models. Keep this as a small regression case. The 32³ tests have many
more objects and still exhibit failures.

## 2026-12-14 · 08 · Frozen 32³ confirmation and residual alternatives

Synthetic sparse reference, ICs 170–181, two concentrations. The paired
seeds and the readouts were fixed before scoring. [Full tables](PRIORITY_SYNTHETIC.csv)
include all 14 readouts across the three 24-field panels. Precision,
recall, power errors and photon residuals in the CSV are fractions.
`passing_slope_pairs` is the generic scorer's label for paired response
amplitudes. Here the pairs differ in source concentration only.

| Mode | MAE | Grid errors | abs error > 0.1 | Missed / false | Stable | Reserve | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| supportDual | 0.00127154 | 796 | 721 | 24 / 22 | 220/227 | 19/24 | 4/24 |
| adaptiveNet | 0.00026175 | 179 | 8 | 5 / 4 | 225/227 | 22/24 | 17/24 |
| finiteNet | 0.00022479 | 157 | 6 | 4 / 5 | 226/227 | 22/24 | 17/24 |
| exitNet | 0.00022497 | 158 | 5 | 4 / 4 | 226/227 | 24/24 | 20/24 |
| exitVote | 0.00022521 | 159 | 5 | 7 / 3 | 225/227 | 24/24 | 20/24 |

For exitNet, the worst raw and normalized power errors are 0.47% and
0.44%. Maximum relative ledger residual is 2.72e-16. Each of the four
field failures is an object failure. IC 171 high concentration has two
false islands. ICs 176 and 178 high concentration have one each. IC 174
low concentration recovers 18/19 stable islands, just below 95%.
A missing or unmatched island is counted even if the overall grid score
is high. No matching threshold was changed.

Two further development sweeps compared continuous residual weights
and local fits. The best local fit on the first 48 fields used seven
coefficients, a 0.045 width around 0.9, periodic face information,
a ridge coefficient of 0.2 and ten reweighted least-squares updates.
It reduced false islands from 10 to 8 at 13 misses and recovered one
more stable island. On ICs 170–181, grid errors decreased from 158 to
154, but missed/false stayed at 4/4 and passes stayed at 20/24. This
fit requires an extra encoder view, so it is excluded from inference.

## 2026-12-14 · 09 · Training coverage and update count

Hold the exit inventory and the rest of the pilot constant. Train the
finite residual on eight 16³ fields from ICs 16–19, or add ICs 20–27
at yields 0.92 and 0.98 for a total of 24 fields. In both groups vary
only the number of updates. The increase in training data also increases
yield coverage. Score the same 24 held-out 16³ fields, ICs 200–211.

| Training fields | Updates | exitNet MAE | Grid errors | Stable | Worst raw / normalized PS (%) | Fields passed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 300 | 0.00028700 | 17 | 52/52 | 0.51 / 0.61 | 24/24 |
| 8 | 1800 | 0.00028813 | 15 | 52/52 | 0.50 / 0.61 | 24/24 |
| 24 | 300 | 0.00028417 | 16 | 52/52 | 0.55 / 0.66 | 24/24 |
| 24 | 1800 | 0.00028252 | 16 | 52/52 | 0.50 / 0.53 | 24/24 |

All four exitNet variants have zero missed or false islands here.
boundary38 passes 13/24. More updates alone do not consistently lower
MAE. As a transfer diagnostic, apply these 16³ finite residual weights
to the existing 32³ source features with the same exit inventory.
The 24-field, 1800-update fit lowers MAE on ICs 170–181 from 0.00022497
to 0.00022163, but grid errors rise from 158 to 163 and stable recovery
falls from 226 to 225. Retain the 32³ readout for the larger-grid tests.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m research.pc_transfer_emulator.photon_accounting.island_priority_factorial \
priority_factorial --workers 2 --start 200 --count 12
```

## 2026-12-14 · 10 · Chord lengths at the activation interval

Use the committed v4 model at 8b94e7e8 as the previous control. A scan of
six deliberately selected cases (176+, 130−, 178+, 171+, 149− and 121−)
gave 67, 46, 48, 50 and 54 wrong grids at fixed effective depths of
35, 55, 80, 110 and 220 respectively. Lowering the donor cut from 3% to
1% or 0% at depth 110 left 50 wrong grids. This suggested that a single
depth cannot describe the exposure geometry well.

In v5, calculate the chord between successive ray exits, including the
source half chord. Each group of simultaneous arrivals sees its
photon-weighted chord optical depth. Only the interval containing the
activation uses these coefficients. The earlier and later intervals
retain depth 110. The 20% prefix inventory and projection are unchanged.
The additional network is fitted to this 3% view using ICs 16–19.
The predictor reads only source and capacity. The approximation assumes
z=6.5, 2 cMpc grids, 32 exposures and 8L. The standalone chord predictor
skips the old neural controls.

With the old residual frozen, this change reduced wrong grids from 164 to
105 on both concentrations of ICs 176, 130, 178, 171, 149, 121 and
120–126 (121 counted once). Absolute errors over 0.1 rose from two to
three. At grid (29,16,9) in 178+ the v5 retrained network gives 0.33602,
v4 gives 0.33175 and the sparse target is 0.23345. Both classifications
are correct. This tail affects the continuous field.

| 32³ development set | Model | MAE | Wrong grids | abs error > 0.1 | Missed | False | Fields passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120–131 | exitNet | 0.00022539 | 157 | 2 | 5 | 9 | 14/24 |
| 120–131 | chordNet | 0.00014350 | 97 | 2 | 1 | 10 | 15/24 |
| 140–151 | exitNet | 0.00021679 | 149 | 1 | 8 | 1 | 22/24 |
| 140–151 | chordNet | 0.00013818 | 82 | 2 | 4 | 2 | 22/24 |
| 170–181 | exitNet | 0.00022497 | 158 | 5 | 4 | 4 | 20/24 |
| 170–181 | chordNet | 0.00014319 | 94 | 7 | 1 | 2 | 22/24 |

All 11 large residuals of chordNet on these 72 fields overpredict xHI
in the high-concentration arm. The worst is 0.70718 vs 0.33336 at
(17,21,0) in 179+. The bounded neural update can move xHI by at most
0.015 before projection. Test whether allowing downstream membership
to change at activation addresses these tails. Keep the unmodified
chordNet and chordVote as controls for fresh ICs 230–241.

The six earlier native crops give chordNet MAE 0.00019900, one wrong
grid, primary errors 0.6411% / 0.6699%, and six reserve passes. exitNet
had MAE 0.00030228 and four wrong grids. Those crops lack independent
96-direction stability labels. The [v5 table](PRIORITY_CHORD.csv)
records sparse comparisons, with power errors in fractional units.

## 2026-12-14 · 11 · Update which downstream grids receive photons

Parent commit 1f86859f. The largest v5 errors were too large for the
bounded residual to remove. Use a compressed graph to update which grids
receive illumination when an intervening grid opens. Each link stores
one starting exposure. Each site resolves angular ranks in at most one
activation interval, which can trigger other sites within that interval.
Unactivated sites pool incident fluence. The last interval also resolves
sites within 0.16 mean H of exhaustion. Early leakage is approximate.

This hybrid emulator still traverses spatial paths. It avoids replaying
a full radiation history and never calls a teacher at inference. The NN
uses an additional static 20% view and a 2 × 24 SiLU residual. Net applies
the bounded correction, Blend uses half of it, Vote adds the isolation
adjustment, and Old uses the v4 exit estimate. All use the same projection.

Numerical checks changed the implementation. A late activation must
preserve the triggering link's full remaining yield. Truncation created
a 6.4e-10/H defect on 16+. Compensated sums avoid a 1.76e-11/H defect in
a uniform 32³ field at yield two. Close a depleted site relative to its
own density. Check the raw balance before projection. A bounded pool of
256-byte pages holds 15 links per page. Its dense 128³, 384-direction
upper bound is about 13.3 GiB per field before input and readout arrays.

| 32³, ICs 120–131 | MAE | Wrong grids | abs error > 0.1 | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chordNet | 0.00014349 | 97 | 2 | 1 | 10 | 228/230 | 15/24 |
| event03 | 0.00010279 | 61 | 0 | 0 | 4 | 229/230 | 20/24 |
| event03Net | 0.00010185 | 67 | 0 | 0 | 6 | 229/230 | 18/24 |
| eventAll | 0.00004553 | 36 | 0 | 0 | 4 | 229/230 | 20/24 |
| eventAllNet | 0.00004523 | 37 | 0 | 0 | 4 | 229/230 | 20/24 |

event03 keeps the 3% donor cut. eventAll retains all positive donors.
Removing the cut improves MAE more than adding the NN. On ICs 170–181
event03Net reduced wrong grids from 94 to 55 and errors over 0.1 from
seven to zero. Stable matches rose from 226 to 227 out of 227. One missed
and one false island remained. Both panels are development cases.

The end-to-end 8³ pilot on ICs 260–262 trained on ICs 16–19 for 300
updates. All six fields passed even for chordNet. MAE fell from 0.00018335
for chordNet to 0.00006702 for eventAllNet. Uncorrected eventAll reached
0.00006516. The pilot has too few near-threshold grids to rank the models.

## 2026-12-14 · 12 · Native 32³ check and weight screen

IC 121, lower concentration, yield 0.9551535, 64 cMpc. The native
384-direction calculation took 3041 s on one thread with other tests
running. The sparse 384 map differed from native by MAE 0.00001237,
maximum 0.00199 and one threshold crossing. Score against native 384,
with an independent native 96 map to determine stability.

| Model | MAE | Wrong grids | Missed | False | Stable | Max all-shell PS (%) raw / normalized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary38 | 0.00100268 | 17 | 0 | 1 | 17/17 | 0.529 / 0.535 |
| chordNet | 0.00014400 | 4 | 0 | 1 | 17/17 | 0.190 / 0.201 |
| event03Net | 0.00009806 | 3 | 0 | 0 | 17/17 | 0.056 / 0.058 |
| eventAll | 0.00005645 | 3 | 0 | 0 | 17/17 | 0.036 / 0.036 |
| eventAllNet | 0.00005558 | 3 | 0 | 0 | 17/17 | 0.033 / 0.033 |

Only one arm has completed this native check so far. A single sparse versus
native threshold change matters when any false island fails a field.

On the same eight training fields vary width (12 or 48), threshold
weight (0 or 6), smoothing scale (0.00025), steps (5400) or initialization
and sampling seed (71251) one at a time. Test the median of the eight
heads and a two-seed average. ICs 120–131 give a narrow MAE range of
0.00004495–0.00004549. Uniform and long training each remove one false
island, giving 21/24. Increasing the threshold weight leaves four false
islands. Freeze all settings for ICs 230–241.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
python -m research.pc_transfer_emulator.photon_accounting.island_event_control \
  activation_dev --start 120 --count 12 --dimension 32 --steps 1800 --workers 3
python -m research.pc_transfer_emulator.photon_accounting.island_event_sweep \
  weight_dev --start 120 --count 12 --dimension 32 --workers 3
~~~

## 2026-12-14 · 13 · Frozen all-emitter predictions and yield transfer

Use the graph at 21d7f616 and archive the fitted parameters in
[activation_32_z65.json](activation_32_z65.json). This file holds the
32³ synthetic chordNet, event03Net and eventAllNet heads. Each used
ICs 16–19, two concentrations, yield 0.9551535, z=6.5, 2 cMpc grids,
8L and 1800 updates. Its SHA256 is
`599b90388dfecc3da8c777e0779a3ee211fc74676288a73de34c2e94473ae22c`.
Keep the 16³ and 8³ weights separate. No L256 labels went into the fit.

Rebuilt the 56 early 3% views after hardening the numerical guards.
The largest raw xHI change was 0.00580, with zero changes in the raw
xHI > 0.9 masks. Refitting the 3% head changed the 170–181 event03Net
count from 55 to 56 wrong grids. Use the updated
[activation scores](PRIORITY_ACTIVATION.csv) for all comparisons.
Power columns are fractions, with both primary and all-shell extrema.
The [chord controls](PRIORITY_CHORD.csv) cover the same new 32³ panel.

| Frozen 32³ comparison, ICs 230–241 | MAE | Wrong grids | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supportDual | 0.00132230 | 874 | 30 | 27 | 165/174 | 7/24 |
| chordNet | 0.00014482 | 83 | 2 | 2 | 174/174 | 22/24 |
| event03Net | 0.00010249 | 52 | 1 | 0 | 174/174 | 24/24 |
| eventAll | 0.00004372 | 28 | 1 | 0 | 174/174 | 24/24 |
| eventAllNet | 0.00004363 | 27 | 1 | 0 | 174/174 | 24/24 |
| eventAllBlend | 0.00004348 | 27 | 1 | 0 | 174/174 | 24/24 |

eventAllNet achieves minimum precision 99.58%, minimum recall 99.67%,
maximum primary power errors 0.0333% and 0.0294%, and maximum relative
ledger error 2.48e-16. All 12 paired concentration responses pass.
At grid (29,2,14) of 235− the reference gives 0.900616 and eventAllNet
gives 0.899580. The missed singleton lies outside the stable subset.
The original criteria allow a missed unstable object. Report its count
even for a passing field. No object with eight or more grids was missed,
unmatched or spurious on this panel.

On independent 16³ ICs 270–281, eventAllNet passes 24/24, with zero
missed or false islands, 72/72 stable matches and MAE 0.00005680.
Reuse those exact 16³ weights at yields 0.80, 0.88, 0.99 and 0.998 on
ICs 290–301. eventAllNet passes 24/24 with 77/77 stable, one missed
island, zero false and MAE 0.00007685. The uncorrected graph passes
24/24 at MAE 0.00007570. Retain eventAllBlend as the main candidate
for further testing. It gives the smallest MAE among these three
readouts on each of the three 32³ panels and both 16³ panels. Their
differences are small compared with the benefit of including weak donors.

## 2026-12-14 · 14 · Cost of suppressing isolated false islands

In 120–131 the four eventAllNet false islands are isolated grids
with predictions of 0.900007–0.900499. The deepest reference value
is 0.896923. Use training ICs only to estimate quantiles of the
uncorrected projected graph's signed residual, reference minus graph.
Weight by proximity to 0.9 (Gaussian width 0.02) and the most neutral
periodic face (logistic width 0.01). Apply the smoothly weighted offset
to the reference network and project to the same inventory. Keep the
threshold fixed. The 10th and 40th percentiles are −0.000466 and
−0.0000685 respectively.

q40 reduces false islands from four to two, with zero misses on
120–131, giving 22/24 passes. q10 leaves one false and adds a miss.
On 230–241, q10 increases misses from one to four while q40 leaves
one missed. A gate pass can conceal this regression. See the
[weight screen](PRIORITY_WEIGHTS.csv). Keep q40 experimental.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
p=research.pc_transfer_emulator.photon_accounting
python -m "$p.island_event_control" train270 --start 270 --count 12 --dimension 16 --steps 1800 --workers 2
python -m "$p.island_event_verify" train270/activation_model.json stress16 stress --workers 2
python -m "$p.island_event_verify" research/pc_transfer_emulator/photon_accounting/activation_32_z65.json \
  native121minus native --ic 121 --arm -1 --energy 0.9551535 --threads 1
~~~

The native command is an expensive compute-host check. It verifies
96 and 384 independently, and can resume its own signed checkpoints.
With the final weights the 121− run reproduced the field result above.
Computing all twelve predictions together took 41.1 s including setup
on this host under concurrent load. This is a single timing sample.

## 2026-12-14 · 15 · Additional paired 32³ check

After 703397c6, apply the same frozen weight screen to ICs 310–315,
both concentrations. No new training or retuning. This run scores the
all-emitter network and its ablations. The half blend was outside this
screen. The reference network has the exact same parameters as
eventAllNet. It recovers 127/127 stable objects, with two missed
singletons and zero false islands, and passes 12/12 fields. Primary
power errors reach 0.0386% raw and 0.0319% normalized.

The two new 32³ panels (230–241 and 310–315) yield the following totals.
Both share training ICs, and the two concentrations of each IC share
a density field. Earlier diagnostic panels are excluded.

| Variant | Mean absolute error | Wrong grids | Missed | False | Stable | Passing fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncorrected eventAll | 0.00004462 | 44 | 3 | 0 | 301/301 | 36/36 |
| eventAllNet | 0.00004447 | 44 | 3 | 0 | 301/301 | 36/36 |
| Wide (48) | 0.00004462 | 43 | 3 | 0 | 301/301 | 36/36 |
| Repeat seed | 0.00004421 | 46 | 3 | 0 | 301/301 | 36/36 |
| q10 | 0.00004452 | 48 | 7 | 0 | 301/301 | 36/36 |
| q40 | 0.00004447 | 44 | 3 | 0 | 301/301 | 36/36 |

No tested neural variant improves the island counts over the
uncorrected all-emitter graph on these two panels. The extra runs
argue against a strong asymmetric correction. Preserve all three
misses in the comparison. The stable subset alone cannot establish
perfect recovery. On the development panel, four false islands
still prevent acceptance of the unmodified network in all fields.

~~~bash
python -m research.pc_transfer_emulator.photon_accounting.island_event_sweep \
  weight310 --start 310 --count 6 --dimension 32 --workers 4
~~~

The command refits deterministically before testing. For the reported
run the existing weights were loaded directly. All refitted heads were
checked for equality with the originals on the earlier training ICs.

## 2026-12-14 · 16 · Single-mode inference timing

Run each standalone predictor twice on IC 121−, first in the order
eventAllBlend, event03Net, chordNet and then in reverse. Use one thread,
a warm compiler cache, cached geometric stencils and preloaded 32³
source and capacity. Include encoding, the network and projection.
No saved input features or teacher arrays are passed to predict.

| Mode | First (s) | Second (s) | Native MAE | Wrong grids |
| --- | ---: | ---: | ---: | ---: |
| chordNet | 11.64 | 11.97 | 0.00014400 | 4 |
| event03Net | 9.61 | 11.72 | 0.00009806 | 3 |
| eventAllBlend | 14.82 | 16.41 | 0.00005584 | 3 |

Both passes returned identical error counts and MAE. The 3% cut is a
speed candidate. Keep all emitters for the lower continuous error.
Measurements include contention from concurrent native validations.
The earlier 3041 s reference also wrote checkpoints. Use a dedicated
benchmark to measure throughput on larger volumes.

## 2026-12-14 · 17 · Check the failed 176+ singleton with the native solver

The two longer native jobs resumed from authenticated checkpoints after
their initial time budgets ended. Native 96 and 384 each completed 32
doses for both arms of IC 121 and the high-concentration arm of IC 176.
All three forecasts were also recomputed from cached input-only views.
The archived weights reproduce the field MAEs to within 1e-10.
[Per-field measurements and reference hashes](PRIORITY_NATIVE32.csv)
use fractional power errors.

| 32³ native development subset | MAE | Wrong grids | Missed | False | Stable | Passing fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chordNet | 0.00014320 | 12 | 0 | 2 | 31/31 | 1/3 |
| eventAll | 0.00004720 | 5 | 0 | 0 | 31/31 | 3/3 |
| eventAllNet | 0.00004687 | 5 | 0 | 0 | 31/31 | 3/3 |
| eventAllBlend | 0.00004686 | 5 | 0 | 0 | 31/31 | 3/3 |

On 176+ the false singleton at zero-based grid (24,5,4) had xHI 0.922680
in supportDual, 0.923448 in exitNet and 0.924011 in chordNet. Native 384
gives 0.894155, sparse 384 gives 0.894021 and native 96 gives 0.531449.
event03Net gives 0.898515 and eventAllBlend gives 0.895971. The change
in graph membership resolves this specific failure even without the NN.
Across the three cases the largest primary errors of eventAllBlend were
0.0172% raw and 0.0173% normalized.

On the single complete IC 121 pair, eventAllBlend has absolute response
errors 0.0001025 percentage points in volume and 0.0000189 in mass.
The two arms use synthetic source concentrations. No physical slope,
other redshift or L256 result follows from these checks. Both ICs were
used during development.

~~~bash
p=research.pc_transfer_emulator.photon_accounting
w=research/pc_transfer_emulator/photon_accounting/activation_32_z65.json
python -m "$p.island_event_verify" "$w" native121plus native --ic 121 --arm 1 --energy 0.9551535 --threads 3
python -m "$p.island_event_verify" "$w" native176plus native --ic 176 --arm 1 --energy 0.92 --threads 3
~~~

## 2026-12-14 · 18 · Give faint emitters fewer directions on the same graph

Parent 8506c72eb121a770ef7051e9dce59bd58ffbdc7b. The 3% cutoff saved
time but lost two islands and created three on the new 32³ panel. Keep
all positive emitters. Assign 96 directions where emitted photons per
local H are at most 0.01, 0.03 or 0.10, and 384 elsewhere. Each emitter
uses a unit quadrature. Rank the combined chords by physical distance
before wrapping and debit one shared neutral inventory. The old uniform
path remains the default. Separate homogeneous-limit tests reproduce
the original 96 and 384 fields exactly.

Use z=6.5, 2 cMpc grids, 8L, 32 exposures and separate sparse 96 and
384 trajectories for stability and scoring. Fit on ICs 16–19 at
0.9551535 photons/H. Reuse the verified training and development cases
after matching both input arrays. Development ICs 120–125 and new
ICs 340–345 each cycle through 0.92, 0.9551535 and 0.98, with two
source concentrations per IC. The two arms share a density cube.
These synthetic responses do not measure the physical escape-fraction slope.

All heads use 1800 AdamW updates and seed 71250. The mixed Net heads
are separate 2 × 24 SiLU residuals. Blend halves each new correction.
Transfer halves the frozen eventAll correction without retraining.
The raw modes use no NN. directNN is a 2 × 48 SiLU network with 25
source and density features, periodic Gaussian averages, a training-only
reserve fraction and the same local absorption bound. It has no graph
or measured onset convergence and fails that check. No inference path
uses a reference field.

On development, mix030Transfer recovered 126/126 stable objects, had
18 wrong grids and zero misses or false islands in 12 fields. The full
mixed residual created one false singleton. The original eventAllBlend
also had one false singleton, at IC 120− (22,15,7). Its xHI was 0.900017
against sparse 384 at 0.896923. mix030Transfer predicted 0.899908.
On this panel eventAllBlend still had the lower MAE, 0.00004677
against 0.00005730. Keep both for the independent comparison.

| New ICs 340–345 | MAE | Wrong grids | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| directNN | 0.063754 | 13654 | 368 | 0 | 0/122 | 0/12 |
| event03Blend | 0.00009688 | 33 | 2 | 3 | 121/122 | 9/12 |
| eventAll | 0.00004467 | 13 | 0 | 0 | 122/122 | 12/12 |
| eventAllNet | 0.00004447 | 14 | 0 | 0 | 122/122 | 12/12 |
| eventAllBlend | 0.00004439 | 14 | 0 | 0 | 122/122 | 12/12 |
| mix010Transfer | 0.00004500 | 15 | 1 | 0 | 122/122 | 12/12 |
| mix030 | 0.00005507 | 19 | 1 | 0 | 122/122 | 12/12 |
| mix030Transfer | 0.00005511 | 18 | 1 | 0 | 122/122 | 12/12 |
| mix100Net | 0.00012334 | 40 | 3 | 2 | 122/122 | 11/12 |

The missed island at IC 345+ (22,28,2) is a singleton. Sparse 384
gives 0.900216 and sparse 96 gives 0.000000. eventAllBlend gives
0.900187 and mix030Transfer gives 0.899262. The stable subset excludes
this miss. One other reference singleton is attached in eventAllBlend.
Retain the full model for precision. The cheaper option trades one
miss for lower cost on this panel. Comparing with the 3% cutoff,
it removed all three false islands and reduced misses from two to one.

The 3% mixed graph assigns only 0.662% of photons on average to 96
directions. Mean potential links fell from 12.58 to 6.56 million,
visits from 576 to 302 million, and allocated 256-byte pages from
755347 to 411930. Across the 12 new fields graph-only wall time
averaged 17.84 s for eventAll, 10.04 s for mix030 and 7.55 s for
event03, with two simultaneous and rotating field evaluations under
other CPU load. The 0.10 split cut visits to 204 million but increased
both wrong grids and object errors.

[All 17 variants and gate counts](PRIORITY_MIXED.csv) include fractional
errors for the primary band and all shells separately. On 340–345
mix030Transfer reached 0.0765% raw and 0.0667% normalized primary
error. Its maximum absolute raw ledger defect was 3.03e−15/H or less,
maximum projected relative residual 2.70e−16 or less. Both it and
eventAllBlend passed all six response pairs, all reserve tests, and
the unchanged per-field tests including xHI > 0.9, stable recovery
at least 95%, zero false islands and 5% power. These results concern
the sparse synthetic panel only. They leave the full 120–131
development failures and L256 validation open.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
p=research.pc_transfer_emulator.photon_accounting
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_mixed_screen" mixed340 --workers 3 --start 340 --count 6
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_mixed_benchmark" mixed340/mixed.json times340.csv --ic 340
~~~

The commands regenerate the study without cached views. To use the
transfer variant alone, load activation_32_z65.json as a dictionary
and call island_mixed_model.transfer(weights, source, capacity).
The frozen file retains SHA256
599b90388dfecc3da8c777e0779a3ee211fc74676288a73de34c2e94473ae22c.

[Single-prediction benchmark](PRIORITY_MIXED_TIMING.csv) on IC 340,
both arms, forward and reverse order, one thread, warm compiler and
geometry caches, preloaded inputs. All 20 xHI hashes matched the
independently scored panel. Mean end-to-end wall times were 21.52 s
for eventAllBlend, 13.32 s for mix030Transfer, 11.12 s for mix030,
9.38 s for event03Blend and 0.094 s for directNN. The transfer run
took 38% less wall time than eventAllBlend in this sample. Other
local jobs ran concurrently. The neural-only control failed every
field, including the power test on all twelve.

## 2026-12-14 · 19 · Double the box side at fixed grid spacing

Use the same 32³ weights on IC 320 at 64³, 128 cMpc and 0.9551535
photons/H. The previous 1200 MiB packet limit failed for both sparse
384 trajectories. Reuse the 96 controls and all-emitter predictions.
The independent 384 retries at 3700 MiB took 646 s and 837 s. Check
the new generator against the saved source and density arrays.
Reconstruct neither predictions nor parameters from the test labels.

| One 64³ IC pair | MAE | Wrong grids | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| directNN | 0.068594 | 16521 | 439 | 0 | 0/129 | 0/2 |
| eventAll | 0.00004092 | 16 | 1 | 0 | 129/129 | 2/2 |
| eventAllBlend | 0.00004074 | 16 | 1 | 0 | 129/129 | 2/2 |
| mix030 | 0.00005284 | 21 | 1 | 0 | 129/129 | 2/2 |
| mix030Transfer | 0.00005278 | 21 | 1 | 0 | 129/129 | 2/2 |

The [transfer table](PRIORITY_TRANSFER64.csv) records every mode.
The same object was missed at IC 320− (2,1,13). Sparse 384 has
0.900038, sparse 96 has 0.899078, eventAllBlend has 0.899705 and
mix030Transfer has 0.899771. Neither hybrid resolves this marginal
singleton. Both passed reserve, ledger and the concentration pair.
Peak primary errors were 0.01665% raw and 0.01668% normalized for
eventAllBlend, 0.02041% and 0.02030% for mix030Transfer. The shared
mixed graph and four readouts took 198 and 243 s, compared with 239
and 433 s for the full graph and three readouts under different load.
This is one larger synthetic pair with sparse labels. No new native
or L256 trajectories were run.

~~~bash
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_event_transfer" transfer320 --ic 320 --memory-mib 3700 --mixed-weights mixed340/mixed.json
~~~

76 targeted priority, ordered, event, mixed and box-transfer tests
passed. Ruff checked the edited Python modules. Python emitted a
pytest plugin deprecation warning.

## 2026-12-14 · 20 · Separate prior illumination from arrivals in the current interval

Parent d25f2324115f699a1f020f281f2cb75e3c204f74. Hold the mixed graph,
the frozen half residual, and all evaluation gates fixed. Vary the
approximation for light transmitted before activation on the twelve
32³ development fields from ICs 120–125. Every version recovered
126/126 stable objects and had zero false islands. All passed the
field and concentration checks. A missed object still distinguishes
the opaque variant.

| Leakage treatment | Final interval | MAE | Wrong grids | Misses |
| --- | --- | ---: | ---: | ---: |
| Original | 0.16 tail | 0.00005730 | 18 | 0 |
| Finite prior fluence | 0.16 tail | 0.00005739 | 18 | 0 |
| Original | All illuminated sites | 0.00005737 | 18 | 0 |
| Finite prior fluence | All illuminated sites | 0.00005746 | 18 | 0 |
| No prior leakage | 0.16 tail | 0.00006945 | 26 | 1 |

These options are available in island_event.encode with min_fraction
zero, weak_limit 0.03, leakage set to asymptotic, finite or none, and
resolve_all toggled. The finite form multiplies the exponential inside
the leakage logarithm by 1 − exp(−τ F), with F the aggregate incident
rate times the link's prior exposure. Keep the original leakage and tail.

A separate numerical experiment exposed a dependence on the periodic
origin. The earlier graph recomputed the prior column after arrivals
during the current interval. When several links arrived together,
their order could affect that estimate. The start variants freeze
the incident rate, remaining neutral column and number of old incoming
links at the start of each exposure. A link arriving later retains its
own transmitted fluence. The graph still activates each site at most
once and reuses the existing 64-byte site records.

The carry variants also allow an activated site's small unabsorbed
balance to be paid by previously deferred rays at the following exposure.
They subtract each debit once before advancing its link. Already spent
ranks are eligible. For a newly resolved rank the eligibility rises
linearly from zero to one as the optical depth of the excess column
rises from 36 to 41, weighted by the available fraction of this exposure.
The lower limit follows the existing thick-column approximation. The
five-depth taper and limit of 99% of the next exposure are numerical
choices. There is no debit at the last exposure. The raw ledger is
verified before invoking any readout or projection.

Two failures shaped the implementation. An early prototype stored the
delay in a neutral balance slot and failed its raw ledger by 0.00146/H.
A second version conserved photons but offered the entire future rate
when a tiny remaining flux rounded to zero. It changed xHI by up to
0.000763 under a cyclic translation and rescaling. Weighting by the
available exposure alone still changed xHI by 0.000766. The optical
taper removed that sensitivity on this sample. The binary rule was
rejected before comparing external field performance.

[Translation audit](PRIORITY_CARRY_AUDIT.csv) on 24 independent 8³
numerical fixtures, each with uniform and mixed directions. Seeds
90–113 here use a separate random generator and have no relation to
the IC indices in the training or external panels. Multiply both inputs
by four and roll all three axes. Compare the rolled prediction before
projection. The original graph exceeded 2e−10 in 25/48 comparisons,
reaching 5.695e−6 in xHI. The start and tapered carry variants exceeded
it in 0/48 each, with maxima 1.28e−14 and 1.28e−14 or less. The largest
absolute raw ledger defect in all 144 comparisons was below 4.80e−15/H.

~~~bash
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_carry_audit" audit.csv
~~~

95 targeted tests passed, including the cases that exposed the
translation error, paired split isolation, direct controls, upper bounds,
absence of a final-interval debit and the standalone readout. The
existing eventAllBlend path and weights remain available unchanged.

## 2026-12-14 · 21 · Expand training support at fixed optimization cost

Parent ee977aa914683ae87e9ad5c8f5ec68c20fb1f6ca. Lock the tapered
kernel after the 8³ invariance audit. Keep the original 32³ training
ICs 16–19 at 0.9551535 photons/H and add ICs 20–27, using 0.92 on
even ICs and 0.98 on odd ICs. Each IC has both concentrations. Small
uses eight training fields and Expanded uses all 24. This changes the
training ICs and the yield support together. The two effects are not
individually identified.

Train a separate 2 × 24 SiLU residual for each of carryAll and carry030
at each sample size. Use the same 1800 AdamW steps, seed 71250,
smooth-L1 scale 0.002 and learning-rate schedule for all four fits.
Retain the half correction for Small and Expanded. Transfer uses the
earlier eventAll residual at the same amplitude. The graph-free
controls are separately fit on the two training sets. All training
labels are sparse 384 at exposure 32. Neither a held-out field nor
its photon reserve enters inference. No fit changes the xHI mask,
projection, response checks or object requirements.

[Archived graph heads](carry_32_z65_v1.json) contain all five neural
readouts for island_carry_model, the training keys and the original
control hash. SHA256 is
80f07e73fe3f39b10ade6a54d6e5394a5ac1f726d432441becb3b970b84b5026.
The full training run also writes carry.json with both direct controls.
On the two arms of IC 120, regenerated carry inputs and all six raw,
Small and Expanded predictions matched the cached experiment exactly.
97 targeted tests passed including archived inference, a disjoint
stress panel and box-transfer setup. Ruff passed on the new modules.

| Development ICs 120–131 | MAE | Wrong grids | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eventAllBlend | 0.00004521 | 39 | 0 | 4 | 229/230 | 20/24 |
| start030 | 0.00005627 | 34 | 0 | 2 | 229/230 | 22/24 |
| carryAll | 0.00004211 | 35 | 0 | 4 | 229/230 | 20/24 |
| carryAllExpanded | 0.00004186 | 35 | 0 | 4 | 229/230 | 20/24 |
| carry030 | 0.00005361 | 37 | 0 | 2 | 229/230 | 22/24 |
| carry030Small | 0.00005367 | 37 | 0 | 3 | 229/230 | 21/24 |
| carry030Expanded | 0.00005366 | 37 | 0 | 2 | 229/230 | 22/24 |

On development carryAllExpanded reduces mean absolute error by 7.4%
relative to eventAllBlend. The gain mostly comes from the new graph.
The lower-cost carry030Expanded eliminates the 120− and 126− false
islands but still has two on 130−. At the first corrected position
the predicted xHI is 0.8999992, within 1e−6 of the mask boundary.
The sole stable object on 128+ overlaps the prediction but fails
the matching criterion. This field fails the 95% test. The two new
candidate families therefore address different errors.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
p=research.pc_transfer_emulator.photon_accounting
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_carry_control" carry346 --workers 3 --start 346 --count 6
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_carry_stress" carry346/carry.json stress352 --start 352 --count 6 --workers 2
w=research/pc_transfer_emulator/photon_accounting/carry_32_z65_v1.json
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_carry_stress" "$w" carry320 --transfer-ic 320
~~~

## 2026-12-14 · 22 · Independent yield and box checks

Use commit 757c9618761f234f34a5ebe343c5dd65acf94b7f with the
archived heads. Keep the 32³ development ICs and the earlier 340–345
comparison separate. ICs 346–351 cycle through 0.92, 0.9551535 and
0.98 photons/H. ICs 352–357 cycle through 0.84, 0.90 and 0.995
outside the training interval. Both panels use the same pair of
synthetic source concentrations, sparse 96 stability labels, sparse
384 targets, z=6.5, 8L and 32 exposures. Inference uses only source,
hydrogen capacity and the prefit weights.

| ICs 346–357 | MAE | Wrong grids | Missed | False | Stable | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eventAllBlend | 0.00005891 | 46 | 2 | 1 | 232/232 | 23/24 |
| carryAll | 0.00005447 | 40 | 1 | 1 | 232/232 | 23/24 |
| carryAllSmall | 0.00005432 | 40 | 1 | 1 | 232/232 | 23/24 |
| carryAllExpanded | 0.00005420 | 41 | 1 | 1 | 232/232 | 23/24 |
| mix030 | 0.00007222 | 60 | 4 | 1 | 232/232 | 23/24 |
| mix030Transfer | 0.00007219 | 61 | 4 | 1 | 232/232 | 23/24 |
| carry030 | 0.00006827 | 55 | 2 | 1 | 232/232 | 23/24 |
| carry030Transfer | 0.00006834 | 55 | 2 | 1 | 232/232 | 23/24 |
| carry030Expanded | 0.00006831 | 54 | 1 | 2 | 232/232 | 22/24 |
| directSmall | 0.078204 | 42001 | 674 | 17 | 0/232 | 0/24 |
| directExpanded | 0.080799 | 42047 | 726 | 0 | 0/232 | 0/24 |

**Accuracy candidate.** carryAllExpanded lowered paired mean MAE on
all 12 ICs relative to eventAllBlend, by 7.99% overall. Against the
same graph without an NN it improved nine paired means and reduced
overall MAE by 0.50%, with one more wrong grid and unchanged island
counts. The full graph recovered a missed singleton on 355− at
(20,17,29). Sparse 384 gives 0.901254, eventAllBlend gives 0.899351
and carryAllExpanded gives 0.900676. The latter still missed (3,7,29)
in that field. Its reference value was 0.900087. Three reference
singletons joined larger predictions across the panels, compared
with one for eventAllBlend. The improvement in MAE therefore coexists
with a loss in exact object separation.

**Lower-cost candidate.** carry030 uses no residual NN. Against mix030,
it lowered paired MAE on every IC, reduced overall MAE by 5.47% and
halved zero-overlap misses. It averaged 282 million visits per field
against 550 million for carryAllExpanded. Expanded training removed
one more miss in this branch but added a false island at 355− (28,7,20).
Sparse 384 gives 0.899735 and carry030Expanded gives 0.900034. Keep
the raw carry030 comparison for speed and object precision.

**Remaining failure.** Every tested hybrid in the 346–351 panel
produced a false island on 349−. At (20,26,15) sparse 384 gives
0.899678, eventAllBlend gives 0.900031 and carryAllExpanded gives
0.900103. The 95% stable gate alone cannot identify this failure.
On 352–357 carryAllExpanded and carry030 passed all twelve fields.
The two direct networks failed power on every new field. Their small
projected ledger residuals alone provide no evidence of spatial accuracy.

Both candidates passed 24/24 reserve and primary power checks and
12/12 synthetic response pairs. For carryAllExpanded the worst primary
errors were 0.0277% raw and 0.0340% normalized. The maximum absolute
volume and mass response errors were 0.000323 and 0.000198 percentage
points. For carry030 these four values were 0.402%, 0.280%, 0.002025
and 0.001867. Across the two candidates the peak raw ledger defect
was below 4.16e−15/H and the projected relative residual below
4.15e−16. The next-exposure payment reached 0.000127 photons/H
per field. No field used more than 99% of an eligible link's next
exposure.

**Repeat 64³ transfer.** Reuse the same IC 320 and reference arrays
from entry 19. The cheaper carry030 reduced MAE from 0.00005278 for
mix030Transfer to 0.00005073, with 21 wrong grids for both. Its
prediction at the missed 320− singleton increased from 0.899771
to 0.899814. The miss persisted, and one reference singleton became
attached. Both fields passed all formal tests. This repeat adds no
independent IC. No native trajectory or real L256 field was evaluated
in this round. Physical slope and other redshifts remain unverified.

[Summary by panel](PRIORITY_CARRY.csv) and
[per-field diagnostic rows](PRIORITY_CARRY_FIELDS.csv) use fractional
power errors. The latter file covers selected graph variants, repeats
the pair response on both rows and lists failed gates. The previous
development results and the repeated 64³ check are excluded from the
24-field table above.

### Inference cost for the two candidates

[Single-mode timings](PRIORITY_CARRY_TIMING.csv) come from IC 346
at 0.92 photons/H. Load the input arrays and warm the compiler and
geometry caches. Run the seven modes separately, forward and in reverse,
for each arm. All 28 hashes matched the independently scored forecasts.
Each time includes the source encoder, applicable readout and projection.
Other local computations ran concurrently.

| Predictor | Mean wall seconds | Mean CPU seconds |
| --- | ---: | ---: |
| eventAllBlend | 11.77 | 11.74 |
| mix030Transfer | 6.92 | 6.87 |
| start030 | 7.41 | 7.38 |
| carry030 | 8.33 | 8.29 |
| carry030Expanded | 8.60 | 8.58 |
| carryAllExpanded | 12.97 | 12.93 |
| directExpanded | 0.055 | 0.055 |

carry030 took 36% less wall time than carryAllExpanded. It took 20%
longer than mix030Transfer. The direct neural control was far faster
but recovered none of the stable islands. The measured speed applies
to this pair. The earlier IC 340 timings had different machine load.

~~~bash
uv run --no-project --offline --with pytest --with ruff python -m "$p.island_mixed_benchmark" carry346/carry.json times346.csv --ic 346
~~~

### Two further pairs at the original yield

After comparing the two candidates, run ICs 358 and 359 at 0.9551535
photons/H without changing any weights. This small check uses the same
sparse settings, with independent new 32³ density realizations. The
[summary](PRIORITY_CARRY_NOMINAL.csv) and
[field diagnostics](PRIORITY_CARRY_NOMINAL_FIELDS.csv) are separate
from the earlier selection panel.

| Model | MAE | Wrong grids | Stable | Missed | False | Fields passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eventAllBlend | 0.00003702 | 4 | 28/28 | 0 | 0 | 4/4 |
| carryAll | 0.00003451 | 2 | 28/28 | 0 | 0 | 4/4 |
| carryAllExpanded | 0.00003437 | 2 | 28/28 | 0 | 0 | 4/4 |
| mix030Transfer | 0.00005127 | 5 | 28/28 | 0 | 0 | 4/4 |
| carry030 | 0.00004896 | 3 | 28/28 | 0 | 0 | 4/4 |
| directExpanded | 0.059975 | 4660 | 0/28 | 71 | 0 | 0/4 |

Both candidates passed the two response checks and all four field
checks. Worst primary errors were 0.0182% raw and 0.0171% normalized
for carryAllExpanded, 0.0760% and 0.0693% for carry030. The two pairs
do not resolve the failures at 128+, 130− and 349− or the 64³ miss.

~~~bash
uv run --no-project --offline --with pytest --with ruff python - <<'PY'
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from research.pc_transfer_emulator.photon_accounting import island_carry_stress as test

head = json.loads(Path("carry346/carry.json").read_text())
core, extra, _, _ = test.main.panels(346, 6)
keys = [(i, j, 0.9551535) for i in (358, 359) for j in (-1, 1)]
with ProcessPoolExecutor(2) as pool:
    cases = list(pool.map(test._case, keys))
test.main.control._panel(
    Path("nominal358"), head, core + extra, keys, cases,
    readout=test.Readout, schema="synthetic-carry-nominal-v1",
)
PY
~~~

Use carryAllExpanded as a precision candidate and carry030 as a
lower-cost baseline. Do not promote either to a general validated
emulator. Preserve the existing frozen weights and all object checks.
The next comparison should examine connectivity at 128+ and the
illumination received by isolated grids in low-concentration fields.
ICs 340–359 have now been evaluated. Future blind panels must use
new paired realizations.

## 2026-12-14 · 23 · Why 128+ still fails

Follow-up on 7dcfe53f12b712ba7f1c5a9609f8b6dd5f66cfc5.

In this development field at 0.98 photons/H, both sparse resolutions
isolate the grid at (19,27,7). The 384 reference has xHI 0.983544
there and carryAllExpanded predicts 0.983534. The error that changes
connectivity is one face away, at (18,27,7). Sparse 384 gives
0.899923 and sparse 96 gives 0.858234. eventAllBlend, carry030 and
carryAllExpanded give 0.900212, 0.900219 and 0.900214 respectively.
No other face neighbour crosses 0.9. All 16 graph readouts attach
the stable singleton to a 696-grid component, reducing its IoU to
1/696. The [centre and all six neighbours](PRIORITY_IC128_BRIDGE.csv)
give the input ratio and each predicted xHI.

For diagnosis only, remove the connecting grid from a copy of each of
the three masks and repeat the existing periodic six-neighbour object
score. Recovery changes from 0/1 to 1/1 with zero false islands in each
case. This intervention never enters inference or the reported scores.
A future model should estimate illumination at potential connections
as well as at isolated peaks.

## 2026-12-14 · 24 · Marginal-connection readout

Follow-up on caa5f4603e4e510ac8d75b28c950ceff75ce19e6. This is a
sparse synthetic 32³ experiment. It is neither a native small-box nor
a real L256 validation, and the two concentration arms are not a
physical escape-fraction slope.

I added a source-only marginal-connection readout. It starts from the
frozen carry graphs, examines cells within 0.03 of xHI=0.9, and encodes
the six face neighbours plus the sizes of components obtained after
removing all marginal cells. Reference xHI is used only to fit the
ridge head on ICs 16–27. It is absent from `prepare`, `predict` and the
topology rule. The frozen activation and carry archives were not
modified. The reproducible fit/evaluation driver is
`island_bridge_control`; `island_bridge_verify` evaluates a locked
archive without fitting.

### Development selection

ICs 120–131 remained the development block. I screened residual-ridge
penalties 1, 10, 30 and 100 with clips 0.001–0.005, then 16 weighted
threshold-classifier settings. The threshold objective was rejected:
at its best it left four false islands and the 128+ stable shortfall.
The residual head reduced carryAllExpanded from 35 to 30 wrong grids
and four to three false islands, but did not recover the missing stable
object. It also changed carry030 from two to three false islands.

The diagnostic in the preceding section motivated a separate finite
topology operation: lower a cell only when it is within 0.001 above the
neutral threshold and is the sole marginal connection between a
one-grid component and a component of at least 128 grids. The selected
rule recovered 230/230 stable objects instead of 229/230 for all three
bases. For carryAllExpanded, this changed 35 to 36 wrong grids, retained
four false islands and increased passing fields from 20/24 to 21/24.
For carry030 it changed 37 to 38 wrong grids, retained two false islands
and increased passing fields from 22/24 to 23/24. Thus the IC 128
failure is fixed, but the development panel still does not meet the
zero-false-island requirement. Exact rows are in
[PRIORITY_BRIDGE_DEVELOPMENT.csv](PRIORITY_BRIDGE_DEVELOPMENT.csv).

### Independent paired panels

Before adding the explicit topology operation, the residual head was
locked and tested on fresh ICs 380–385 at three yields. It did not
generalize an improvement: carryAllExpanded and its correction both
recovered 126/127 stable objects with zero false islands and 12/12
passing fields; wrong grids changed from 15 to 16 and mean MAE from
4.15348e-5 to 4.15629e-5. This negative result prevented promotion of
the learned residual head.

After selection on development only, the topology rule was locked and
tested on fresh ICs 400–405. No test label influenced the rule or its
weights. All 12 base and topology fields passed power, reserve, photon
ledger, endpoint, onset, grid and object gates. Both recovered all
111 stable objects with zero missed and zero false islands. For
carryAllExpanded, base and topology results were effectively identical:
15 wrong grids, mean MAE 4.44837e-5, worst primary power errors 0.0303%
raw and 0.0249% normalized, maximum ledger residual 2.56e-16, and all
six response pairs passing. The rule did not fire in this panel, so the
result demonstrates no regression rather than an independent topology
gain. The residual carryAll correction introduced one false island and
is not a candidate. Exact rows are in
[PRIORITY_BRIDGE_EXTERNAL.csv](PRIORITY_BRIDGE_EXTERNAL.csv).

The locked diagnostic archive is `bridge_32_z65_v2.json`. It remains a
research candidate, not a general emulator release. Ruff passed and 23
focused bridge/carry tests passed, including periodic translation,
source-only replay, local bounds and photon closure. A new independent
panel can be run without fitting as follows; ICs 380–385 and 400–405
must not be reused as blind tests.

~~~bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-project --offline --with pytest --with ruff python -m \
  research.pc_transfer_emulator.photon_accounting.island_bridge_verify \
  research/pc_transfer_emulator/photon_accounting/bridge_32_z65_v2.json \
  bridge_external420 --start 420 --count 6 --workers 3
~~~

Next work should target the four development false islands without
loosening xHI>0.9 or any release gate. The old native-384 checks and
real L256 validation remain separate and unresolved by this sparse
experiment.

## 2026-12-14 · 25 · Isolated marginal singleton control

Follow-up on 4ba6d665580793b6d56f31c03d67f318e7b4dcbc. Inspection of
the four carryAllExpanded false objects in the fixed development panel
showed that all were single grids: predicted xHI was 0.900049,
0.900050, 0.900380 and 0.900497, while 384-direction xHI was 0.896923,
0.899750, 0.899271 and 0.899790. The earlier bridge rule could not act
because none connected two components.

I extended the topology operation to treat a predicted singleton as
uncertain only when it has no face-neutral neighbour and lies within a
locked band above xHI=0.9. This is an object/topology condition, not a
global threshold change. Bands 0.0001, 0.0003, 0.0005, 0.001 and 0.002
were compared on ICs 120–131. A band of 0.0005 was the smallest setting
that removed all four carryAllExpanded false islands. The 0.002 setting
was rejected after creating ten misses.

With the selected band, `topo_carryAllExpanded` passed all 24
development fields and all 12 response pairs. It recovered 230/230
stable objects with zero false islands, compared with 229/230 and four
false islands for carryAllExpanded. Wrong grids fell from 35 to 33,
mean MAE changed from 4.185737e-5 to 4.185734e-5, and worst primary
power errors were 0.0392% raw and 0.0380% normalized. One non-stable
singleton was removed, so total missed islands changed from zero to
one. This satisfies the unchanged release definition—per-field stable
recovery at least 95% and zero false islands—but is recorded as a real
trade-off. The full table is
[PRIORITY_BRIDGE_SINGLETON_DEVELOPMENT.csv](PRIORITY_BRIDGE_SINGLETON_DEVELOPMENT.csv).

The rule was then frozen and tested on new paired ICs 420–425 at three
yields. `topo_carryAllExpanded` passed all 12 fields and all six
response pairs, recovered 111/111 stable objects, and produced zero
false islands. It had 13 wrong grids, one non-stable missed singleton,
mean MAE 3.807929e-5, worst primary errors 0.0200% raw and 0.0192%
normalized, and maximum photon residual 1.38e-16. The unmodified base
also passed this panel with 12 wrong grids and no missed objects. Thus
the independent result verifies the gates and photon closure but does
not establish a net field-level improvement outside development. Exact
results are in
[PRIORITY_BRIDGE_SINGLETON_EXTERNAL.csv](PRIORITY_BRIDGE_SINGLETON_EXTERNAL.csv).

The new frozen candidate is `bridge_32_z65_v3.json`; v2 remains
unchanged for reproducibility. Neither 384 label nor any held-out
teacher quantity enters inference. This remains sparse synthetic
evidence only: native small-box and L256 checks are still required
before promotion. ICs 420–425 are now evaluation data and must not be
used as future blind tests.

### Local inference cost

On performance-only IC 430− at 32³, one thread, constructing the two
frozen carry graphs took 20.51 s. Replaying the three carry bases from
that state averaged 0.0188 s. Returning all base, ridge and topology
readouts averaged 0.0608 s, so the six diagnostic readouts added
0.0420 s. These are local wall times, not Gadi benchmarks; no reference
field was generated or inspected for IC 430.

## 2026-12-14 · 26 · Expanded singleton classifier ablation

Follow-up on 2f31a00f7a7fb16c7ef3ba3d3633a257693c3b68. The hard
singleton rule passes the stated gates but removes some real,
non-stable singletons. I therefore tested whether source-only local and
component features could distinguish those objects without a fixed
xHI band decision.

The training set was expanded from 24 to 48 fields. New paired ICs
28–39 used 0.92, 0.9551535 and 0.98 photons/H in a repeating sequence;
only their 384-direction fields entered fitting. ICs 120–131 remained
the separate development set. The fitted classifier used the existing
18 marginal-cell features and balanced ridge loss. I screened penalties
1, 10 and 100, confidence margins 0, 0.2 and 0.5, and candidate bands
0.0005, 0.001 and 0.002.

The added data were still too sparse for this target. Within 0.0005 of
the threshold, the raw carryAll graph supplied five isolated training
candidates: four true and one false. carryAllExpanded supplied four,
all true, so its own classifier was inactive. Transferring the raw
carryAll classifier to carryAllExpanded reduced development false
islands from four to three, retained 230/230 stable objects and avoided
new misses, but only 22/24 fields passed. The other 26 settings did not
reach zero false islands either. This ablation therefore fails the
unchanged object gate and is not promoted. Its frozen receipt is
`bridge_singleton_classifier_ablation.json`, and exact development
rows are in
[PRIORITY_BRIDGE_CLASSIFIER_DEVELOPMENT.csv](PRIORITY_BRIDGE_CLASSIFIER_DEVELOPMENT.csv).
The raw carryAll path is the no-NN graph control; the expanded learned
readout and earlier direct-network controls remain distinct.

For an independent recheck of the current v3 candidate, I then locked
all settings and generated fresh paired ICs 440–445 at the same three
yields. `topo_carryAllExpanded` passed all 12 fields and all six
response pairs, recovered 100/100 stable objects and created no false
islands. It had 12 wrong grids and two non-stable misses, versus eight
wrong grids and no misses for the unmodified carryAllExpanded base.
Mean MAE changed from 4.085739e-5 to 4.086574e-5; worst primary raw
power error remained 0.0168%, and the maximum photon residual was
1.56e-16. The full table is
[PRIORITY_BRIDGE_REPEAT_EXTERNAL.csv](PRIORITY_BRIDGE_REPEAT_EXTERNAL.csv).

Thus v3 passes a second independent sparse panel but remains
over-conservative for marginal true singletons and again provides no
field-level gain when the base already passes. ICs 440–445 are now
evaluation data. The next model should add an independent uncertainty
signal—such as directional illumination variance—rather than further
tuning the xHI band. Native small-box and L256 evidence remain outside
the scope of these sparse synthetic tests.

## 2026-12-14 · 27 · Directionally balanced singleton support

Follow-up on b9f82a583c3deb53d83c9d7f345f0315c5c1ee88. The one real
development singleton removed by v3 had two strongest face neighbours
at xHI 0.887609 and 0.889778, a gap of 0.00217. The four false
singletons had corresponding gaps 0.01397, 0.03189, 0.06598 and
0.33747. This suggests a local illumination-balance signal rather than
another global threshold shift.

I added a directional-support readout. It retains an otherwise
marginal isolated singleton when its two strongest face directions
differ by no more than a fixed gap; the existing one-grid-to-large-
component bridge rule is unchanged. Gaps 0.001, 0.003, 0.005, 0.01 and
0.02 were compared only on ICs 120–131. The smallest setting that
protected the true singleton while rejecting all four false objects
was 0.003.

`balanced_carryAllExpanded` passed all 24 development fields and all
12 response pairs, recovered 230/230 stable objects, and had zero
missed and zero false islands. Relative to carryAllExpanded, wrong
grids fell from 35 to 32 and mean MAE from 4.185737e-5 to 4.185636e-5.
Worst primary raw and normalized power errors remained 0.0392% and
0.0380%. Relative to v3, it restores the one true non-stable singleton.
The exact table is
[PRIORITY_BRIDGE_BALANCED_DEVELOPMENT.csv](PRIORITY_BRIDGE_BALANCED_DEVELOPMENT.csv).

The rule was frozen before generating paired ICs 460–465. On those 12
fresh fields, both base and balanced models passed every field and all
six response pairs with 102/102 stable objects and zero false islands.
The balanced model had 16 wrong grids and two non-stable misses versus
15 and one for the base; mean MAE changed from 3.989883e-5 to
3.990040e-5. Worst primary raw power error was 0.0159%, and maximum
photon residual was 1.66e-16. No candidate singleton met the balance
protection condition, so the result equals the conservative v3 action
and does not demonstrate an external gain. Exact rows are in
[PRIORITY_BRIDGE_BALANCED_EXTERNAL.csv](PRIORITY_BRIDGE_BALANCED_EXTERNAL.csv).

The frozen candidate is `bridge_32_z65_v4.json`; earlier archives are
unchanged. It is source-only at inference and keeps the raw no-NN graph
controls. It now satisfies every sparse development gate without the
v3 missed singleton, while three independent external blocks show no
release-gate regression but also no improvement over an already
passing base. ICs 460–465 are now evaluation data. Native and real
L256 validation remain required before promotion.

## 2026-12-14 · 28 · Independent 64³ transfer field

Follow-up on d07945d05d9bfde4ce350a30440c779a5068ab2e. I added a
locked-weight 64³ path to `island_bridge_verify` and evaluated fresh
paired IC 480 at 0.9551535 photons/H. The box is 128 cMpc at the same
2 cMpc spacing, with independently generated 96- and 384-direction
sparse references. This is a larger synthetic transfer check, not a
native run or real L256 validation; its concentration pair is not a
physical escape-fraction slope.

All base and topology variants passed both fields, the response pair,
5% power, reserve, photon ledger, endpoint, onset, grid and object
checks. carryAllExpanded recovered 111/111 stable islands with zero
missed and zero false islands. It had 23 wrong grids, mean MAE
3.484934e-5, worst primary raw and normalized power errors 0.0108% and
0.0107%, and maximum photon residual 1.02e-16.

`balanced_carryAllExpanded` also recovered 111/111 stable islands with
zero false islands, but had 24 wrong grids and one non-stable miss;
mean MAE was 3.485076e-5. The balance condition did not protect that
object, so the correction again added no external gain. The raw no-NN
carryAll control also passed, with 22 wrong grids, no missed or false
islands, and MAE 3.500948e-5. Exact results are in
[PRIORITY_BRIDGE_64_IC480.csv](PRIORITY_BRIDGE_64_IC480.csv).

This larger field strengthens the evidence that the frozen carry base
is already robust in sparse transfer tests. The topology readouts solve
specific development failures but should remain diagnostic rather than
replace carryAllExpanded generally. IC 480 is now evaluation data.

### Common v4 evidence set

Combining only the panels on which v4 was directly evaluated—the
24-field development block, 12-field IC 460–465 block and paired 64³
IC 480 field—gives 38 fields and 19 response pairs. The
[aggregate](PRIORITY_BRIDGE_V4_AGGREGATE.csv) shows that
`balanced_carryAllExpanded` passes all 38 fields, recovers 443/443
stable islands, has zero false islands, three non-stable misses and 72
wrong grids. Its weighted MAE is 4.086997e-5; worst primary raw and
normalized power errors are 0.0392% and 0.0380%, and maximum photon
residual is 3.32e-16. The unmodified base has one fewer total miss but
four false islands and the 128+ stable failure, so only 34/38 fields
pass. This comparison supports v4 for the stated sparse object gate,
not as evidence of general physical superiority.

## 2026-12-14 · 29 · Independent-readout singleton consensus

Follow-up on 012370306010a019ab47e4670c0bcbafa50faf7d. A fresh
IC 500–505 panel first confirmed the external trade-off: the unchanged
carryAllExpanded base passed all 12 fields with zero missed and false
islands, whereas the balanced v4 readout introduced three non-stable
misses. These ICs were then used diagnostically and are not treated as
blind evidence. Two of the four development false singletons crossed
below xHI=0.9 in the independent carry030 graph, while the real
development singleton and all three objects removed on IC 500–505
remained neutral. A strongly anisotropic remaining development false
object provided a second source-only rejection signal.

I added a `consensus_*` ablation. It cuts a marginal isolated cell only
when carry030 independently predicts it below xHI=0.9 or the two
strongest face supports differ by more than 0.05. The rule uses only
the source, capacity and frozen graph readouts at inference. Photon
projection, the 5% power gate, reserve, xHI>0.9 object definition,
per-field stable recovery, zero-false requirement and response checks
are unchanged.

On the fixed IC 120–131 development block,
`consensus_carryAllExpanded` reduced false islands from four to one,
retained 230/230 stable islands and introduced no misses. It therefore
improved the base but still failed the strict zero-false gate in one of
24 fields. The already frozen balanced v4 remained the only topology
variant passing all 24 development fields.

The consensus controls were frozen before generating paired ICs
506–511. On these 12 fresh fields, all three compared readouts passed
every field and all six response pairs with 95/95 stable islands and
zero false islands. The base had one non-stable miss, consensus had two
and balanced v4 had three; their mean MAEs were 3.95326e-5,
3.95346e-5 and 3.95362e-5. Consensus therefore interpolates the
base–v4 trade-off but does not improve the blind panel and is not
promoted. Exact rows are in
[PRIORITY_BRIDGE_CONSENSUS_ABLATION.csv](PRIORITY_BRIDGE_CONSENSUS_ABLATION.csv).

The tests cover independent-readout and directional rejection,
periodicity and photon closure; 28 focused tests pass. This is sparse
synthetic evidence only, and the concentration arms are not a physical
escape-fraction slope. Native small-box and real L256 validation remain
required. ICs 500–505 are diagnostic data and ICs 506–511 are now
evaluation data.

## 2026-12-14 · 30 · Wider-yield singleton training

Follow-up on f8cccfc85ee45e8d90466b6940dc61ace70627c7. The learned
singleton head previously had too few counterexamples to support a
release decision. I expanded its 384-direction training split from 48
to 96 fields: ICs 16–63 remain disjoint from development and external
panels, and ICs 40–63 cycle through 0.90, 0.92, 0.9551535 and 0.98
photons/H. The candidate band was widened from 0.0005 to 0.001. No
teacher field enters inference, and the raw carry graph remains the
no-NN control.

For carryAllExpanded, training candidates increased from four all-
positive examples in the earlier narrow classifier to 28 examples:
24 true and four false neutral singletons. The fitted classifier was
therefore active without borrowing the carryAll head. On ICs 120–131,
it recovered 230/230 stable islands and reduced false islands from four
to three, but still failed the zero-false gate in two of 24 fields.
The balanced v4 readout remained the only variant passing all 24
development fields.

Weights and settings were then locked before generating paired ICs
520–525. This fresh panel contains a useful failure of the unmodified
base: carryAllExpanded produced one false singleton, so only 11/12
fields passed. The expanded learned head retained the same false
singleton and also passed only 11/12 fields. In contrast, balanced v4
and the consensus ablation removed the false object, recovered all
117/117 stable islands, passed all 12 fields and all six response
pairs, and introduced one non-stable missed singleton. Their mean MAE
was 4.29865e-5, worst primary power error was 0.03%, and maximum
volume-response error was 8.89e-5 percentage points.

Across the 38-field common v4 evidence set recorded previously plus
this panel, balanced v4 now passes 50/50 fields with 560/560 stable
islands, zero false islands and four non-stable misses. The base passes
45/50 fields with 559/560 stable islands, five false islands and one
non-stable miss. Weighted MAE is 4.137794e-5 for v4 and 4.137679e-5
for the base. Thus v4 now has an independent object-gate improvement,
although the field-level change remains a deliberate false-versus-
non-stable-miss trade-off.

The combined two-model receipt is
[PRIORITY_BRIDGE_V4_AGGREGATE_V2.csv](PRIORITY_BRIDGE_V4_AGGREGATE_V2.csv);
the earlier aggregate is unchanged.

Exact panel rows are in
[PRIORITY_BRIDGE_EXPANDED_TRAINING.csv](PRIORITY_BRIDGE_EXPANDED_TRAINING.csv).
The local six-worker run took 31 min 44 s: 19 min 35 s for training,
7 min 58 s for development scoring and 4 min 11 s for the external
panel. The expanded learned head is not promoted; the training
expansion is retained for subsequent model work. This remains sparse
32³ synthetic evidence, and concentration arms are not a physical
escape-fraction slope. Native small-box and real L256 validation remain
unresolved.

Post-run source-only diagnosis compared the corrected false singleton
on 520− with the real singleton removed on 524−. Their
carryAllExpanded xHI values are 0.900210 and 0.900334; carry030 gives
0.900056 and 0.900263. Both have strongly unequal face support (0.0786
and 0.1293), and the expanded classifier assigns both positive scores
(0.177 and 0.375). Thus another threshold or a larger sample of the
same static features is unlikely to separate this pair. The next model
should expose time-resolved directional fluence or chord-column
statistics before activation, while retaining the current conservative
topology candidate as the release baseline.

## 2026-12-14 — Frozen v4 physical validation campaign

Prepared the [Gadi matrix and recovery guide](GADI_VALIDATION.md) on
parent `8ae81c4c73a6937d66ee5c90bec5e96a9cc18546`. Its 144 L256 pairs and
12 synthetic pairs are a test plan. No new Gadi measurements are included
here. The 48 coevals use the original budget-matched inputs for the three
physical seeds. These are transfer tests of the frozen 32³, z = 6.5 model.
The event optical depths and local bound now follow the actual coeval
geometry. Shared graphs, direct NN and no-NN controls are timed separately.
The existing v4 weights and reports are unchanged.

The separate `direct_32_z65_v1.json` has SHA256
`ff0fe8a77daf990be6048366b89cbd6c56664a6dd8805bc84c94eda3a26be09a`.
The 1800-step direct fit reproduced these weights on both concentration
arms of ICs 16–27. Replaying archived sparse IC 346 at yield 0.92
reproduced all ten previously recorded MAEs for five graph variants.
The seven shared predictions took 22.97 and 28.34 seconds on that local
32³ pair. These are regression timings.

Two separate z = 6.5, 8³ local pipeline checks used 8L, 32 doses,
96/384 directions and yield 0.9551535. On sparse IC 7700 and native
IC 7703 the balanced candidate passed 2/2 fields each, with 1/1 and
2/2 stable islands respectively, no misses or false islands and mean
MAEs 6.3695e-5 and 5.4703e-5. Three stable islands cannot establish
large-box accuracy. The direct control passed 0/2 fields on each pair.

On an independent 16³ synthetic pair (IC 8301, same yield) both v4
fluence probes contracted but failed the pre-existing 1e-9 gridwise
monotonicity check. Increasing the source normalization through
0.999, 0.99999, 1, 1.00001 and 1.001 produced 95 and 30 reversing
grids. The maximum increases were 2.3721e-4 and 5.0694e-7 in xHI.
Peak relative ledger residual was 1.671e-16. Repeat predictions were
identical and periodic translations and axis swaps changed zero masks.
The new report exposes these fluence failures separately from the
unaltered field and pair gates. The synthetic arms vary concentration.
Physical slope, resolution transfer and real large-box performance
remain open.

Local verification ran 198 targeted tests covering the new validation
modules, frozen predictors, path and angular controls, native restart,
scoring and mocked PBS lifecycle. Ruff and both shell syntax checks
passed. No user queue was modified in local tests.

### Follow-up on 87ac333a — nearly neutral projection

An extra uniform 8³ endpoint probe at z = 20 and yield 0.0001 failed
with an unbracketed Brent root. Subtracting two total neutral masses
near the local upper bound erased the sign of the endpoint residual.
The projection now solves for the unfilled mass via expit(−t) near
that limit. This retains the target mass, original bounds and ledger
tolerance. The regression failed before the change and passed after it.
The expanded targeted suite passed 213 tests. A separate ten-case
nonuniform 8³ stress test with float32 sources, z = 20 to 3 and yields
from 0 to 6 returned finite forecasts for all seven modes. Its largest
reported photon residual was 2.231e-12.

Re-scoring both synthetic IC 8301 arms against locally computed 16³
native 8L, 32-dose 96/384 labels after the fix reproduced the previous
MAEs exactly. The v4 candidate passed 2/2 coevals and the concentration
response. MAE was 5.342e-5, worst primary raw and normalized errors
were 0.02755% and 0.03507%, and 6/6 stable islands were recovered with
zero misses and false islands. The unbalanced carryAllExpanded base
gave the same island counts and practically identical MAE. The
direct-only NN missed 15 islands, with MAE 0.08727. The local fluence
inversions above remain unresolved. No L256 pass follows from this pair.

For the same IC 8301 pair, 96 directions changed 24/62 mask grids and
4L at 384 directions changed 15/35 relative to the native 8L384
32-dose reference. Both comparisons failed the primary power test in
both arms. Doubling to 64 doses changed 3/4 mask grids, with all-shell
raw errors of 0.615%/1.115%. Sparse 8L384 changed zero mask grids
and differed by MAE 1.443e-5/1.003e-5. The numbers in each pair follow
negative/positive synthetic concentration. The candidate agreement with
a fixed discretization is tighter than several reference refinements.

### PBS controller recovery for the e21b8203 campaign

The reported restart reached a stored attempt without a job ID before
it issued any new qsub. The original qsub outcome is unknown. The old
controller rejected an empty qselect result even on explicit retry.
The recovery controller pins the original campaign and worker revision
with `retry --work`, reattaches a unique active job, or retains the old
attempt as inactive after two successful empty owner/name checks five
seconds apart. It stops on query errors and ambiguous replies. It also
records qsub diagnostics and can recover an accepted job after a lost
reply. No scientific settings, outputs or thresholds changed.

All 63 local validation tests passed, including 18 controller tests
with simulated PBS responses. Live Gadi submission and the original
server response have not been verified here.

### Native C²-Ray H+He adaptation on 51e9b9e0

Added [a separate paired teacher](C2RAY_MATCHED.md) using the pinned
garrelt C²-Ray3Dm1D_Helium a363656f short-characteristics solver and
the verified 21cmFAST L256 matched sources. No 8L labels, ES ionization
fields or NN outputs are passed to the solver. The existing teacher,
validation campaign and emulator remain unchanged. A logging-only FORMAT
fix is now selectable for native builds. The guarded edit matched the
pinned radiation_sed_parameters.f90 SHA256 and changed one log descriptor.

The default experiment uses both physical escape slopes with the common
flat cumulative budget at every endpoint. Interval source weights come
from trapezoidal endpoint rates. Only global budget increments are used,
including one declared startup interval from 20.5 to 20. The additional
SFR-rate and fixed-exposure coeval controls use different clocks. The SFR
integral from z = 20 to 6.5 on the matched falling inputs is 0.32711943,
0.33082067 and 0.33011178 per mean nucleus for seeds 107031, 107097 and
107137, respectively. The corresponding flat cumulative targets are
0.95515349, 0.96499281 and 0.96470181. Comparing these histories at the
same redshift without controlling emission would confound the interpretation
of a change in recombination.

Local `test_dense_transport_input_readback` used synthetic lognormal
16³ spatial maps with the archived means of all 288 fields, a synthetic
128³ gas grid reduced to 16³ for each seed, RNG 20261215 and 1 or 2
substeps. Across 576 endpoint checks, the largest relative error in the
cumulative photons read from the binary input was 4.44e-16. Maximum
relative per-grid nucleus-count error was 8.88e-16. These measurements
precede transport. The end-to-end IO fixture uses a simulated solver
return and correctly rejects a 2% photon deficit despite a completed pair.

The existing C²-Ray suite and new tests passed 172 tests locally. Ten
native tests were skipped because compiled backends or the upstream build
environment were unavailable. The local MPI wrapper lacks gfortran. The
four new Python files passed Ruff and both launch scripts passed bash -n.
Mock submissions verified the pinned script and single-job behavior.
No Gadi job was submitted. Native convergence, runtime, transport ledger,
source and gas resolution, temperature, slope response, island accuracy
and spectra remain unverified. The pilot uses 16³ in 256 cMpc with gas
contrast frozen at z = 8. It cannot validate the 128³ morphology.

### Original-kernel control for the fbe1124c paired teacher

The new `original` mode replays each slope from its exact saved `input.bin`
on garrelt/C2-Ray3Dm1D_Helium a363656f. The former diagnostics-off build
still changed the nominal SED declaration. The pristine build skips that
edit, the logging patch and counters, checks every compiled upstream
source against the lock and verifies the native 50000 K and clumping 1
settings. Both builds share the external driver and generated mesh,
abundance and cosmology configuration. Compiler, configuration hashes,
physical controls, MPI layout and measured SED integrals are checked.
This isolates the combined effect of the adapter build changes on the
native solver. It cannot test shared input mapping or isolate recombination.

One 32-CPU job runs the original control if a single completed pilot is
available, or both builds from scratch if there is no prior pilot. The
paired input remains seed 107031, 256 cMpc, 128³ reduced to 16³, fixed
z = 8 overdensity, 20.5 startup and 48 matched endpoints z = 20 to 3,
one substep, both escape slopes, 4 MPI ranks and 8 threads per rank.
A partial pilot or multiple candidates block implicit selection.
The two source populations have distinct spatial rates and the same
emission budget at each step. Each binary is verified before and after
the original launch. The completed pilot stays read-only.

See [control outputs](C2RAY_MATCHED.md#original-c²-ray-control-at-identical-settings)
for the 13 per-epoch field tests, xHI > 0.9 masks, zero-overlap island
counts, raw and normalized 5% primary spectra, native recombination
statistics, signed slope responses and equal-xHI R(k). Missing primary
counters leave the original ledger null. No emulator gates changed.

The local C²-Ray and paired suites passed 202 tests, with 11 native
tests skipped. Ruff and both Bash syntax checks passed. Real binary
codecs with simulated transport covered the 48-epoch schedule on
synthetic maps, both identical and perturbed outputs, digest mismatches
and read-only reuse. An injected 0.2 xHII change at one rising grid
gave one false island and a 20/4096 percentage-point response change.
A halved synthetic B amplitude gave 75% raw and zero normalized error.
Fake PBS tests verified one submission and refusal of incomplete runs.
The local MPI wrapper lacks gfortran. Neither a Gadi submission nor a
native numerical comparison was performed here. Upstream FORMAT
compatibility, native convergence, costs and agreement remain open.

### Independent input check following 8d613d7f

The returned shared-binary run for seed 107031 reported zero differences
in the 13 fields and 96/96 primary power comparisons. Both executables
consumed the same adapter output. That control did not exercise an
independent construction of the physical inputs.

The [catalog control](C2RAY_MATCHED.md#independent-source-catalog-control)
reuses only the completed adapted calculation as the comparison target.
The new route starts from the raw matched s and c maps, the template and
the frozen budget audit. It builds independent physical catalogs and
advances the original H+He solver using the upstream source reader.
The new main supplies the indexed gas and times because the shipped test
main prescribes uniform density and a different schedule. The grid,
seed, paired escape laws and clock design remain fixed. The prior
adapter binary is decoded for a preflight audit after catalog generation
and is never passed to this solver. The source readback records each
position and the physical rate after the native normalization.

Locally, test_dense_independent_inputs used RNG 20261215, synthetic 128³
lognormal gas with log width 0.6 and emission maps of widths 0.7 and
1.3 scaled to the archived means and cast to float32. These maps use
their own post-cast means in mock receipts. Using the real-map receipt
for a synthetic realization had correctly failed the identity check.
The full file comparison covered 48 epochs, 4096 sites and both arms
at 16³. Maximum relative differences were 6.44e-15 in luminosity,
2.22e-15 in density and 4.44e-16 in timing. Simulated MPI tests rejected
changed source coordinates, a 2% input flux change and a 3% source
readback error. No tolerances were relaxed.

215 local tests passed and 12 native tests were skipped. Ruff and both
Bash syntax checks passed. The new Fortran main was preprocessed and
parsed but the local environment lacks gfortran. The independent native
comparison, real spatial maps and runtime remain unverified. The shared
physical source prescription and the adapted ledger require separate
scientific checks.
