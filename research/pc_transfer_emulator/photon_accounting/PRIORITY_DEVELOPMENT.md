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
