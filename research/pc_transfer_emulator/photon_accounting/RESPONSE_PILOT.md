# Neutral hydrogen at the end of reionization

On 34 new coevals, the response emulator reduced mean absolute grid error
by 12.1% and mean absolute neutral mass fraction error by 46.5% relative to
the [geometry model](GEOMETRY_PILOT.md). The number passing the joint 5%
primary power test was unchanged. Five fields passed all simultaneous field
and source-amplitude checks. The model remains experimental.

## Paired evaluation

The 34 fields share 18 previously unused initial conditions. They include 16
dense and diffuse pairs at matched yield and two larger cubes. Each field
has equal weight. Grid and island counts are pooled. The 72 fields examined
in the geometry study were used for development. We froze both sets of
predictions, with five amplitudes per field, before evaluating the two new
panels. Each input uses 2 cMpc cells, 8³ or 16³ grids and eight box lengths.
The 1536-direction teacher is the target. A separate 384-direction teacher
identifies stable components by periodic six-face connectivity and overlap
IoU above 0.5. Strong neutral grids have \(x_{\rm HI}>0.9\).

| Held-out measure | Geometry | Response |
| --- | ---: | ---: |
| Mean grid MAE | 0.008077 | 0.007096 |
| Mean absolute mass fraction error | 0.000482 | 0.000258 |
| Both volume and mass errors ≤ 0.001 | 24/34 | 29/34 |
| Strong neutral grids recovered / missed / spurious | 2213 / 147 / 81 | 2230 / 130 / 80 |
| Grid precision and recall both ≥ 95% | 17/34 | 20/34 |
| Stable islands recovered | 88/99 | 92/99 |
| False islands | 8 | 7 |
| ≥ 95% stable islands recovered and no false islands | 21/34 | 22/34 |
| Primary raw power within 5% | 20/34 | 22/34 |
| Primary mean-normalized power within 5% | 22/34 | 22/34 |
| Both primary spectra within 5% | 20/34 | 20/34 |
| Both spectra within 5% in every measured shell | 12/34 | 15/34 |
| Unabsorbed photons within tolerance | 9/34 | 12/34 |
| Monotone and continuous source response | 34/34 | 34/34 |
| Placement response within tolerance | 16/16 | 16/16 |
| Largest placement response error, percentage points | 0.668 | 0.443 |
| All field and source-amplitude checks | 4/34 | 5/34 |

The field MAE fell in 31 cases. One field gained and another lost the joint
primary power test. At z = 6.5 and more than one photon per H, neither model
passed both primary spectra on any of eight new fields. The median maximum
primary raw error here fell from 106% to 37.7%, and its normalized counterpart
from 18.6% to 10.6%. Across the 72 development cases the total false-island
count rose from nine to ten. Among the 24 adjacent history steps, the largest
absolute volume error fell from 0.112 to 0.090 percentage points and the
largest mass error rose from 0.014 to 0.028 percentage points.

[Paired summary](ISLAND_RESPONSE_SUMMARY.json) · [Per-field scores](ISLAND_OVERLAP_PILOT.csv) · [Amplitude checks](ISLAND_RESPONSE_STRESS.json) · [Training hashes](ISLAND_RESPONSE_TRAINING.json)

## Photon accounting and power

Let \(E\) be the emitted photons per H, \(R\) the escaped plus pending photons
per H and \(M\) the mass-weighted neutral fraction. Accounting gives
\(M=1-E+R\). A closed ledger allows errors in \(R\) and \(M\) of equal size.
The unabsorbed inventory test requires an error no larger than the greater
of 5% of the reference and \(10^{-7}\) photons per H.

We evaluate \(B=x_{\rm HI}\rho_{\rm H}\) and its mean-normalized spectrum.
For any nonzero reference shell and positive means, a raw power ratio \(p\)
implies a normalized ratio \(p(M_{\rm ref}/M)^2\). Minimizing the worse of
the two errors over all possible \(p\) gives the necessary bound

\[
\min_{p\ge0}\max\left(|p-1|,\left|p(M_{\rm ref}/M)^2-1\right|\right)
=\frac{|M^2-M_{\rm ref}^2|}{M^2+M_{\rm ref}^2}.
\]

Seven of the eight high-yield fields already exceeded 5% by this bound.
Correcting spatial structure alone cannot bring those fields into tolerance.
Ionized endpoints use the original rounding test and are counted separately
from measurable spectra. No fractional-error floor was added to the scores.

## Training and inference

* We added 184 native 1536-direction trajectories across 22 new training
  seeds. Reusing 59 earlier trajectories produced 2160 eligible spatial
  exposures. Two frozen CNNs evaluated at 0.94 and 1.018 photons per H
  supply occupancy statistics. A source-density regression and kernel
  regression on yield learn the width of the neutral survival transition.
  Its 164 full-dose training labels span z = 6.5 in the small 8³ geometry.
  The fitted reserve curve enforces nondecreasing absorbed and unabsorbed
  photons. Other geometries keep their previous calibration.
* A spatial residual uses the CNN disagreement, density, source contrast,
  periodically smoothed neutral abundance and illumination through the six
  neighboring faces. Both networks map 82 derived channels through two
  32-unit tanh layers to one log-odds residual. These channels require no
  extra simulation fields. The loss differentiates through a common shift
  of log odds at fixed mass. It combines robust grid and volume errors,
  cross entropy and a spectral term. The early model adds soft labels near
  0.9 to the same continuous prediction. The late model tapers the residual
  near that threshold and retains a separate correction for isolated peaks
  and weak links.
* Each field is evaluated on the same absolute dose knots for all queries.
  The decoder constrains the ordering and local bounds before interpolation.
  A sweep of eight additional source shapes at 130 amplitudes each found no
  increase above \(10^{-9}\) in any grid. The maximum relative accounting
  residual was \(1.09\times10^{-13}\). No teacher field, seed, arm label,
  measured neutral fraction or reference spectrum is used at inference.

## Additional overlap experiment

The first 106 fields informed this follow-up. We added 60 trajectories from
six fresh training seeds, giving 224 full-dose labels in the calibrated
geometry. We regressed \(Z=2\sqrt{MR}\) and recovered the smaller of \(M,R\)
as \(Z^2/[2(\sqrt{Z^2+(E-1)^2}+|E-1|)]\). This avoids cancellation at the
photon balance point. A mass-dependent log-odds transform concentrates the
last neutral pockets at a fixed budget below \(M=0.03\). Each proposal keeps
its original strong-grid mask. Interpolation between proposals and the
change in mass can still affect the final mask.

We fixed this model before opening the new power_v5 panel of 20 fields.
Ten new initial conditions each supply two matched source placements.
Nine pairs are at z = 6.5, where the models have the largest errors.

| New power panel | Geometry | Response | Overlap |
| --- | ---: | ---: | ---: |
| Mean grid MAE | 0.007947 | 0.006612 | 0.006621 |
| Mean absolute mass fraction error | 0.000810 | 0.000320 | 0.000382 |
| Both primary spectra within 5% | 8/20 | 10/20 | 10/20 |
| Both spectra within 5% across measured shells | 5/20 | 7/20 | 6/20 |
| Stable neutral islands recovered | 26/32 | 29/32 | 28/32 |
| False islands | 0 | 0 | 0 |
| Inventory within tolerance | 6/20 | 9/20 | 7/20 |
| All checks per field | 0/20 | 0/20 | 0/20 |

Among the six high-yield fields, the median maximum normalized primary
error fell from 13.3% for response to 4.50% for overlap. Only one passed
both spectra. Aggregate inventory and all-shell accuracy fell. We retain
overlap as an experiment.

### Combined out-of-sample comparison

Geometry and response stayed frozen across both rounds. The combined
comparison covers 54 fields from 28 initial conditions, including 26 matched
pairs. The overlap trial has only the last 20 held-out fields.

| Metric | Geometry | Response |
| --- | ---: | ---: |
| Mean grid MAE | 0.008029 | 0.006917 |
| Mean absolute mass fraction error | 0.000604 | 0.000281 |
| Both mean errors ≤ 0.001 | 38/54 | 45/54 |
| Missed / spurious strong grids | 184 / 84 | 159 / 86 |
| Stable islands recovered | 114/131 | 121/131 |
| False islands | 8 | 7 |
| Both primary spectra within 5% | 28/54 | 30/54 |
| Both spectra within 5% in every shell | 17/54 | 22/54 |
| Inventory within tolerance | 15/54 | 21/54 |
| All checks per field | 4/54 | 5/54 |

All 26 pairs met the placement tolerance. Both models passed the ledger,
endpoint and source-response checks on all 54 fields. Of 14 late 8³ fields
above one photon per H, none passed both primary spectra with response.
In 12 of those fields the mass error alone precluded a pass. The paired
384-direction spectrum also failed the primary test in 15 of the 54 fields.
That comparison measures sensitivity to angular order.

[Combined summary](ISLAND_OVERLAP_SUMMARY.json) · [All per-field scores](ISLAND_OVERLAP_PILOT.csv) · [Overlap amplitude checks](ISLAND_OVERLAP_STRESS.json) · [Additional training hashes](ISLAND_OVERLAP_TRAINING.json)


## L256 on Gadi

Run in a persistent terminal at the repository root.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh response-candidate
~~~

The controller does metadata I/O and PBS submission only. It reuses a verified
geometry campaign when available, can adopt its trained control, and prepares
missing prerequisites in stages. It starts each task family with one probe and
allows up to 32 outstanding jobs. It never issues qdel or creates a chain of
PBS dependencies. Repeating the command resumes a disconnected controller at
the same revision. Use the following to see progress from a second terminal.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh response-status
~~~

The output directory is
~~~text
/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/response-candidate/
~~~

Inspect **adopted.json** for the selected heads, **response.json** for the
self-contained model and **summary.json** for release criteria and paired
changes by cohort. **response-retry** is for a stopped run after addressing
the recorded cause.

L256 has three registered training seeds. The small-box survival fit and
overlap correction lack the required training coverage at that scale.
The L256 worker recalibrates the inventory on matched native exposures and
fits spatial residuals on 8, 16, 24 and 32 doses of both slopes. The two
checks hold out one training seed at a time for the added fits. The CNN
backbone has already seen the training seeds. The fixed front correction
uses the two available L256 predictors and reuses the original CNN output
as its anchor. A failed training check retains the prior inventory or the
front-corrected geometry respectively. Signed receipts identify these choices.

Fitting uses 8 CPUs and 64 GB. Response comparisons use 8 CPUs and 48 GB,
with independent 32-CPU transport workers where needed. The complete Gadi
evaluation covers 206 fields, 103 actual rising/falling pairs and 188 adjacent
steps. The matched-yield dense/diffuse experiments above test placement only.
The release decision requires the complete independent Gadi evaluation.

## Reproduction

First reproduce the previous [geometry pilot](GEOMETRY_PILOT.md) through
training and reference generation. Keep the same WORK directory. These
commands are for a compute allocation. Independent case preparation accepts
a repeated --case argument. The small-box study used the same accelerated
native transport implementation checked in the geometry study. These
commands use the stock solver. We repeated the dense 120907011 case at
0.84 photons per H and the diffuse 120907075 case at 1.005 at both 384
and 1536 directions. All four stock runs matched the accelerated ion
arrays byte for byte and their accounting states agreed after excluding
the checksum and kernel identifier.

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg=research.pc_transfer_emulator.photon_accounting
for split in fineearly finelearn finewide reservoir knee pulse32 wideextra transition; do
    python -m "$pkg.island_geometry_data" prepare --split "$split" --data "$WORK/$split"
done
for panel in response_v3 confirmation_v4 power_v5; do
    python -m "$pkg.island_distilled_score" prepare --panel "$panel" --references "$WORK/refs/$panel"
done
run=("$pkg.island_response_pilot" --output "$WORK/response")
python -m "${run[@]}" fit --geometry "$WORK/paired/geometry.json" --data "$WORK"
python -m "${run[@]}" freeze
python -m "${run[@]}" score --references "$WORK/refs"
python -m "${run[@]}" stress
python -m "${run[@]}" extend --data "$WORK"
python -m "${run[@]}" --overlap freeze
python -m "${run[@]}" --overlap score --references "$WORK/refs"
python -m "${run[@]}" --overlap stress
~~~
