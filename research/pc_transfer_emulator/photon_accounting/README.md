# Photon accounting across escape-fraction slopes

At fixed redshift and initial conditions we compare neutral hydrogen fields for
`ALPHA_ESC=+0.5` and `−0.5` at `log10(fesc10)=−1.22`. All contrasts below
are rising minus falling. The original arm fixes the photon yield. The matched
arm recomputes the two native emissivity grids with `POP2_ION` adjusted to
the flat-slope cumulative photon budget for that seed and redshift. The box is
256 cMpc. The L-INTEGRAL control uses ACG sources with recombinations, spin-temperature fluctuations and photoheating feedback switched off. Each redshift is an independent coeval with the same initial phases.

## Testing whether the slope reversal survives photon accounting

The native option `PHOTON_CONS_TYPE="continuous-budget"` replaces the discrete
ionization decision by a constrained fit to the excursion-set source field.
For cell $i$, let $q_i$ be the maximum escaped-photon supply per absorber over
the native filter radii, including the unsmoothed cell. With $C_i$ available
atoms and $E$ escaped source photons in the box, choose
$y_i=\mathrm{clip}(q_i-\lambda,0,1)$ so that
$\sum_i C_i y_i=\min(E,\sum_i C_i)$. This is the unique weighted least-squares
allocation on positive-capacity cells. The physical assumption is eventual
absorption in a closed box. The returned neutral fraction is $1-y_i$.
The native code independently counts the float32 output and reports its
rounding remainder. [Native method and applicability](../../../tools/README_global_budget.md)

The public Python interface passed all 18 native-budget tests, including the
local-only limit when the maximum radius is smaller than a cell. Two
`run_coeval` calls from the Linux CPython 3.12 wheel at $z=8$ gave independent
relative photon residuals of $-4.20\times10^{-17}$ and $-5.60\times10^{-17}$
for the falling and rising slopes. After the radius and error-handling fix,
five comparisons on unchanged fixed-radius inputs gave bit-identical neutral
grids to the native binary used for the larger simulation runs. These
comparisons include a regenerated $128^3$ matched-budget coeval and an
independent $128^3$ Gadi field at both its original and rescaled yield.
[Public-interface results and binary fingerprints](verification/public_python_validation.json)

To interpret the slope, define $\Delta$ as rising minus falling. In a single
coeval let $w=C_i/\langle C_i\rangle$, and let $A$ be the independently measured
absorbed inventory. Then
$\Delta x_{\rm HI,V}=\Delta x_{\rm HI,M}-\Delta\langle(w-1)x_{\rm HI}\rangle$.
At fixed density the finite model has
$\Delta x_{\rm HI,M}=(-\Delta E+\Delta E_{\rm escape}+\Delta E_{\rm pending})/C$.
The escaped count here is radiation reaching the tracing boundary after
leaving galaxies. Pending photons are the numerical transport remainder.

For the three archived $128^3$ seeds at $z=7.5$, keeping the galaxy photon
yield fixed gives a closed-budget neutral-mass contrast of +0.19277. Stock ES
overcounts ionizations in the rising arm relative to the falling arm by
0.28142 per atom, enough to reverse the response. The observed volume
contrasts are −0.13571 (stock) and +0.20370 (finite). Matching the source
budgets changes the question. At the same redshift the finite volume contrast
becomes −0.01561, with a mass contrast of only +0.0000022. At matched $z=6.4$
the finite mass contrast of +0.02342 plus a +0.00325 spatial-weighting term
give the measured volume contrast of +0.02668.
[Reconstruct all 720 archived coevals](verification/slope_attribution.json)

The finite and closed boundaries cannot produce identical histories once
$E\ge C$ and a finite field has surviving neutral gas. A bounded closed solution
then has $x_{\rm HI}=0$ on every positive-capacity cell, for any possible ES
ranking. The controlled change of tracing length uses a periodically repeated
copy of the *same* density and source fields, keeping the cell size and opacity
fixed. It tests sensitivity to propagation distance without changing local
emissivity, phase or resolution.
At matched $z=6.4$, the mean $32^3$ volume contrast across three seeds fell
from +0.02947 to +0.00780 when each source could illuminate two periods instead
of one (24 directions, eight emission doses). The copies have identical fields
cell by cell. This provides a sensitivity measurement of the late signal.
[Paired boundary results](verification/boundary_periods_z6p4.json)

### Native continuous-budget measurements

All values below are rising minus falling in volume-averaged neutral fraction.
Each entry averages the same three $128^3$ realizations. The closed control
used independently regenerated $384^3$ initial conditions. Stock volume
fractions in the 36 selected coevals reproduce the archived Gadi values to
$4.26\times10^{-7}$. Finite values in this table come from the original campaign.

| Redshift | Galaxy photon yield | Stock ES | Continuous-budget ES | Finite transport |
| --- | --- | ---: | ---: | ---: |
| 8.5 | Matched | −0.03612 | −0.00410 | +0.00418 |
| 7.5 | Original | −0.13571 | +0.18833 | +0.20370 |
| 7.5 | Matched | −0.27134 | −0.02229 | −0.01561 |
| 6.4 | Matched | −0.12019 | 0.00000 | +0.02668 |

The maximum hydrogen-weighted mass error in these 36 native coevals is
$2.51\times10^{-14}$ per atom. At $z=7.5$ the matched finite difference in
volume follows from the density weighting of the surviving neutral gas.
At $z=6.4$ complete absorption forces the closed field to zero. Across all
720 archived coevals, 102 have enough emitted photons to ionize the whole
box but retain finite-path neutral gas. In 41 of these the surviving neutral
volume exceeds one percentage point.
[Paired fields and measured inventories](verification/continuous_es_N128_36_fields.json)

The full native replay covers 720 coevals and 288 paired slope contrasts at
$128^3$ from $z=20$ to 3. All independently regenerated source budgets and
stock field means pass their comparisons to the Gadi archive. The largest
stock volume discrepancy is $1.40\times10^{-6}$. All 720 source-grid hashes
differ between the two builds. The independent count on the new maps gives
a maximum closed mass error of $3.99\times10^{-14}$ per H and maximum
relative ledger residual of $2.22\times10^{-16}$.

At a finite-reference effect size of at least one percentage point, 57 of
58 original-yield contrasts and 15 of 36 matched-yield contrasts retain
their direction and clear the threshold in the closed solution. Of the
remaining 22, 21 fall below the threshold. In the last case (matched seed
107031 at $z=6.5$), the closed volume contrast is −0.01051 and the finite
contrast is +0.02133. The mean absolute contrast error over all 144 pairs
per arm falls from 0.02879 to 0.00197 at original yield and from 0.05659 to
0.00508 at matched yield.

A stronger test uses the attainable neutral volume at fixed closed mass.
Putting that neutral mass in the densest cells first minimizes volume;
putting it in the least-dense cells first maximizes it. With the regenerated
densities, 47 finite volumes lie outside the closed range by at least one
percentage point, including six coevals below nominal saturation. For the
rising member of the outlying pair, $E/C=0.95515$ bounds the closed volume
between 0.01961 and 0.08098, while finite transport gives 0.10621.
Both slopes emit the same photon budget to $8\times10^{-9}$ per H.
Finite-path escape is 0.013672 per H for falling and 0.038837 for rising.
The extra 0.025165 escaping photons per H in the rising field explains the
mass contrast. Subtracting the 0.003834 change in density weighting gives
the measured +0.021331 volume contrast.
[Full-resolution validation](verification/continuous_history_native_N128.json) ·
[48-redshift contrasts](verification/continuous_history_native_by_redshift_N128.csv) ·
[Per-coeval inputs and results](verification/continuous_history_native_N128.csv.gz)

We tested the finite learned model directly on both source fields of this
exception. Their source and capacity hashes match the local 720-case replay.
The rising-minus-falling volume contrast is +0.021331325, within
$2.15\times10^{-8}$ of the Gadi finite reference. The corresponding neutral
mass contrast is +0.025164891, within $1.79\times10^{-8}$ of the reference.
The maximum delivered-field ledger residual is $2.22\times10^{-16}$. This
test compares the new fields with published Gadi scalar measurements.
[Paired inference and photon counts](verification/finite_resolved_outlier_N128.json) ·
[Reproduce this test](finite_slope_case.py)

For six $32^3$ nested threshold crossings near $z=7.5$, a yield perturbation
of about $3.8\times10^{-7}$ photons per atom changed the maximum neutral
fraction anywhere by at most $1.03\times10^{-6}$ with the continuous
projection. Stock ES changed the tracked cell by 0.763–0.996. The archived
$128^3$ seed 88231 has $E/C=1.12044$ at $z=6.25$. For its threshold test we
rescaled its source to a pivot of 0.5 photons per atom. The maximum changes
in the finest interval were 0.999965 (stock), 0.499510 (global-budget)
and $1.014\times10^{-6}$ (continuous-budget).
[Six slope controls](verification/continuous_thresholds_n32.json) ·
[Independent archived grid](verification/continuous_thresholds_n128.json)

At $128^3$ all six matched $z=7.5$ slope and seed crossings also passed. At
$\Delta E/C=(3.72$–$3.77)\times10^{-7}$, the maximum change in any cell was
0.99629–1.00000 for stock, 0.18098–0.59420 for global-budget, and
$8.75\times10^{-7}$–$1.36\times10^{-6}$ for continuous-budget. The initial
single-precision FFT implementation failed the contraction criterion for all
three rising-slope fields. The production implementation uses double-precision
FFTW for the scoring filters.
[Science-resolution threshold experiments](verification/continuous_thresholds_n128_slopes.json)

The 576 full-history $32^3$ continuous-budget fields and independently evaluated
finite reference fields cover three seeds and 48 redshifts. The maximum
closed mass error was $2.10\times10^{-12}$ per atom. Of 89 finite slope
contrasts reaching one percentage point, 63 were recovered with a resolved
response in the same direction. The other 26 fell below that threshold, 24
of them in the matched arm. The model saturated prematurely in 61 coevals.
Both one-percent power tests passed in 84 of 409 coevals with finite signal.
The mean and worst cell MAE were 0.01811 and 0.1550. The finite learned
opacity model is the supported choice for reproducing this finite transport
reference and its morphology. It includes an explicit propagation calculation.
[Full-history field measurements](verification/continuous_history_N32.json)

Matching the reionization stage also exposes spatial differences. At five
neutral-volume targets between 0.9 and 0.1, the $32^3$ comparison has 420
primary shell measurements from 60 paired histories and targets. With raw
power and mean $B$ each interpolated to the target, just 3 of 420 satisfy
both the raw and normalized 1% criteria. At $x_{\rm HI,V}=0.5$ the median
continuous-to-finite normalized power ratio is 0.939 (range 0.584–1.139).
The data also include the alternative normalization applied before interpolation.
[Stage-matched shell measurements](verification/continuous_history_matched_power_N32.csv.gz)

At $128^3$ we measured the spectra of 105 distinct continuous-budget
snapshots bracketing the same five stage targets. The finite reference uses
Gadi's archived bracketing spectra. All 60 case–target pairs are bracketed
in both models. Among 1,860 primary shell measurements ($k=0.0313$–$0.7614$
cMpc$^{-1}$), none satisfy both 1% tests and 55 satisfy both 5% tests using
the interpolated target mean. At $x_{\rm HI,V}=0.5$, the median
continuous-to-finite power ratio is 0.689 before normalization and 0.604
after normalization, with normalized ratios from 0.388 to 1.092.
[Science-resolution summary](verification/continuous_history_matched_power_N128.json) ·
[Generate the shell-level inputs, brackets and ratios](continuous_history_matched.py)

Direct comparison to twelve independently solved $128^3$ finite reference
fields at $z=7.5$ confirms all six closed-ES slope directions. The
continuous-budget fields have mean MAE 0.1721, spanning 0.1274–0.2259.
None of the twelve meet the joint strong-neutral precision and recall
requirement, or the joint raw and normalized 5% power requirement.
[Paired three-dimensional field checks](verification/continuous_history_N128.json)

At $32^3$ the finite $z=7.5$ matched volume contrast is positive. Translating
both source fields by the same half-box distance with the gas held fixed
preserves each source power spectrum and photon budget. Averaged over the
three axes and seeds, the contrast changes from +0.01097 to +0.00150.
The mean mass contrast stays below 0.00007. This intervention measures the
importance of source placement relative to the absorbers at this resolution.
[24 finite-transport runs](verification/source_translation_z7p5.json)

Resolution also changes this response. Independently generated $32^3$,
$64^3$ and $128^3$ native sources give finite matched volume contrasts of
+0.01097, +0.00278 and −0.01561 at $z=7.5$. Conservatively averaging the
same fine source and absorber grids into blocks gives +0.00452, −0.00645
and −0.01561 at those resolutions, with fixed total photons per atom.
Rescaling the independently generated $64^3$ source to the fine photon
budget gives +0.00305. Both $64^3$ finite responses lie below one percentage
point. The fine-grid result is resolved against this effect-size threshold;
its magnitude still varies with resolution.
[Resolution and normalization controls](verification/resolution_response_z7p5.json)

In the unscaled archived $128^3$ field for seed 88231 at $z=6.25$, finite
transport leaves 4,070 cells with $x_{\rm HI}>0.9$. Both closed ES
variants saturate. An independent run of the frozen learned opacity model
on the archived source and capacity recovers all 4,070 cells, with zero
false positives, field MAE $1.73\times10^{-10}$, and maximum raw and
normalized primary-shell power errors of $5.25\times10^{-9}$ and
$2.12\times10^{-9}$ as fractions. The baseline stock ES replay matches the
archived stock grid bitwise.
[Full-field scores](verification/heldout_88231.json) ·
[Reproduce with the archived teacher cube](archived_field_comparison.py)

For one $128^3$ matched rising source at $z=7.5$, single-threaded median CPU
times for the ionization step alone were 2.64 s (stock), 7.81 s (global-budget)
and 3.82 s (continuous-budget). The $32^3$ thread-control output was
bitwise identical at one, four and 32 threads.
[Timing and thread measurements](verification/continuous_native_runtime.json)

## What the source counts establish

Let $E$ be the sum of the unfiltered native escaped source field, $C$ the
hydrogen inventory, and $A=\sum_j C_j(1-x_{\rm HI,j})$ the ionized atoms
measured from the returned map. Source escape from a galaxy is included in
$E$. Photons leaving the finite transport path are counted downstream.
The production transport uses a finite path in a periodic density field.

* The stock ES full-cell threshold can change $A$ discontinuously. In the
  archived matched sources at $z=7.5$, $A/E$ averages 0.93822 for falling
  and 1.39343 for rising. The two sources have the same total photon budget
  to the accuracy of the matching calculation.
* The native opt-in `global-budget` mode targets $A=\min(E,C)$ using the
  actual L-INTEGRAL source grid. The calibrated ES barrier and fractional
  boundary return a float32 map. The independently measured utilization gap
  and explicit reservoir are retained. See the
  [native implementation](../../../tools/README_global_budget.md).
* Finite transport has $E=A+E_{\rm escape}+E_{\rm pending}$. At fixed
  density and matched $E$, a difference in the mass-weighted neutral fraction
  follows the difference in the two reservoir terms divided by $C$. The
  measured $+0.023423$ mass contrast at $z=6.4$ is accounted for by the
  different finite-path escape. The solver's stopping threshold separately
  retires residual photon packets. Matching total emission does not set the
  location of the remaining neutral gas.
* The finite learned readout uses the trained scalar opacity response for each
  interaction. It returns the remaining neutral fraction cell by cell, exposes
  escaped and unprocessed photons separately, and recounts absorbed photons
  from the delivered map. This avoids reconstructing a tiny neutral remainder
  by subtracting two box totals. The stored observable uses the same local
  double-precision expression as the finite teacher, `1 - absorbed/capacity`.
  In a nearly ionized matched control at $z=6.1$, the two transport kernels
  returned identical absorbed counts in every cell. Reading the field as
  `(capacity - absorbed)/capacity` gave a 5.239% difference in raw power.
  With the same local readout the fields and spectra agree bit for bit. Neither the source slope nor a teacher output
  is required at inference. The original projection is available via the
  historical interface.
* The periodic comparison moves each excess photon through a sequence of
  nonnegative spatial kernels, debits each donor by the accepted count, and
  mixes remaining photons over the box. It represents complete eventual
  absorption and provides an independent closed-box control.

## Paired results

![Paired rising minus falling response](verification/slope_order.png)

Lines show archived Gadi $128^3$ stock and finite transport means. Shading spans
three initial conditions. Diamonds show independent $128^3$ native global-budget
reruns, with a $384^3$ initial grid. The realization hashes differ between
builds. At $z=7.5$ their stock mean contrasts match Gadi to $1.6\times10^{-7}$.
The figure shows the interval where the histories separate. The tables cover
the 48 sampled redshifts from 20 to 3.

With the finite learned readout, all 576 full-history cases at $32^3$
pass the joint core, power and endpoint comparison. Both power criteria
pass on 409/409 signal-bearing snapshots. Across the entire set there are
zero false or missed strongly neutral cells and zero endpoint errors. Field
MAE averages $1.45\times10^{-10}$ and peaks at $1.92\times10^{-9}$.
The maximum delivered-field relative ledger is $1.28\times10^{-14}$.
The maximum discrepancy in the paired volume contrast is
$2.33\times10^{-11}$. The learned model agrees in sign on all 89 paired
contrasts where the teacher response reaches one percentage point.

| Mean contrast at $z=7.5$ | Stock ES | Global-budget ES | Finite PC |
| --- | ---: | ---: | ---: |
| Original, volume | −0.135714 | +0.183330 | +0.203699 |
| Original, mass | −0.088654 | +0.192766 | +0.191913 |
| Matched, volume | −0.271340 | −0.035236 | −0.015610 |
| Matched, mass | −0.223764 | −0.000000027 | +0.000002202 |

At matched $z=8.5$ the native global-budget volume contrast is −0.00197 and
finite transport gives +0.00418. At matched $z=6.4$ the closed model saturates
on every seed while finite transport gives +0.02668 in volume. At $z=7.5$ the independently generated
$128^3$ control comprises all 12 coevals (three seeds, two slopes, two arms).
Replaying finite transport recovers the archived Gadi volume and mass
fractions to $3.35\times10^{-8}$ and $3.10\times10^{-8}$, respectively.
Both closed models recover the sign of the volume contrast on all six
paired comparisons. Each passes the closed mass check on 12/12 coevals and
the joint finite core/endpoint/power criteria on 0/12. Their mean field MAEs
relative to finite transport are 0.1183 (global-budget ES) and 0.1050
(periodic sharing). These are
testable differences between the assumptions. The uncorrected ES ordering
also changes with grid resolution. In the original $z=7.5$ arm it is positive
at $32^3$ and negative at $128^3$.

On the $32^3$ grid the full-redshift control contains 576 comparisons per
method (3 seeds × 48 coevals × 2 yield arms × 2 slopes). Both closed
candidates satisfy the closed mass tolerance on 576/576. Relative to finite
transport, native global-budget passes the combined morphology, endpoint
and raw/normalized spectral checks on 416/576 and multiscale periodic on
429/576. Both prematurely saturate 61 coevals when judged against finite
transport. Use the finite transport boundary when reproducing the finite
teacher's morphology.

For the frozen finite learned model, the final $128^3$ comparison covers all
twelve $z=7.5$ coevals. All twelve analytic reference grids were recomputed.
Eight learned fields were newly evaluated. Four earlier forward measurements
for seed 107137 have identical native-input and regenerated-reference hashes.
All twelve pass both 1% power tests on all 31 primary shells, with zero false
and missed strongly neutral cells. The worst field MAE is
$3.85\times10^{-9}$. Maximum raw and normalized relative power errors are
$1.63\times10^{-9}$. The mean original and matched volume contrasts are
+0.20369912 and −0.01561023; the largest error in any of the six paired
contrasts is $4.52\times10^{-12}$.
[Per-field evidence and input identities](verification/finite_canonical_N128.json)

The threshold experiment holds density, seed and slope fixed while varying
only the yield. It follows the same stock cell throughout nested input
intervals. At the six $z=7.5$ crossings, a step of about
$3.8\times10^{-7}$ photons/H still changes stock $x_{\rm HI}$ by
0.763–0.996 in that cell. On the same inputs the maximum changes anywhere in
the finite teacher and finite learned fields are both $7.8\times10^{-6}$.
The native count calibration eliminates the tracked-cell jump; the largest
remaining change elsewhere is 0.020 at this input step. The float32 count
tolerance limits the interpretation of narrower numerical derivatives. The
finite teacher and the independent periodic control have different absorption
laws at box saturation.

The historical seed 105242 at $z=6$ is a separate endpoint regression. In the
independently generated $128^3$ box, finite transport leaves one neutral grid
cell at $(99,81,23)$ with $x_{\rm HI}=7.66054\times10^{-15}$. The old
projected model returns zero everywhere. The finite model with the local
`1 - absorbed/capacity` readout recovers the same cell with zero field MAE
and zero raw and normalized shell error. The independently measured ledger
is $1.45\times10^{-16}$. The Gadi pilot can repeat the same comparison on
the original stored input and production checkpoint.

## Final checks before training a field emulator

From the research branch on the Gadi login node, run

```bash
bash research/pc_transfer_emulator/photon_accounting/run_final_gadi.sh submit
```

The launcher first audits the archived 720 coevals, the saturated matched pair
at $z=6.4$, and the 12-field frozen opacity benchmark. It also prints the
prospective train, validation, blind and regression seed groups. Once training
samples exist, run `python3 -m research.pc_transfer_emulator.photon_accounting.pretraining_audit --manifest samples.csv`. Each row
needs `seed,split,ic_sha256`, with the SHA-256 of the entire parent initial
density grid before any cropping. Include `z,case` to measure coeval coverage.

The submit command uses the archived Gadi matched sources for three seeds at
$z=6.4,6.5$ in the 256 cMpc box on the native $128^3$ grid. It schedules
48 PBS jobs, each requesting 32 CPUs, 128 GB and 24 hours. Each falling or
rising source is evaluated at the production setting (one tracing period, 96
directions, 32 doses). The three separate runs double the tracing period,
increase the angular sampling to 384 directions, or use 64 doses.
Extending the path periodically repeats the same
source and density fields at the original 2 cMpc cell size. Each worker checks
the source identity and photon inventory and checkpoints completed doses.
Repeat `submit` after a walltime interruption to resume the unfinished cases.
If the matched archive is installed elsewhere, set `PC_ACCOUNTING_MATCHED`
to its revision directory before running the launcher.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_final_gadi.sh status
```

The summary is written to
`/g/data/qp00/$USER/21cmfast_runs/pc_final_teacher_checks_L256_v1/<commit>/summary.json`
when all 48 cases finish. Read `all_slope_checks_passed` and
`all_field_checks_passed` separately. These compare the production teacher to
the three refinements using paired slope shifts, spatial overlap of
`xHI > 0.9` cells and occupied primary power shells. A field-model training run
has a separate validation target on independent seeds.

## Reproduce on Gadi

From the project checkout, with the original budget-match campaign and its
native archives present on disk, run the following commands.

```bash
module load python3/3.12.1
python3 -m research.pc_transfer_emulator.photon_accounting.submit
python3 -m research.pc_transfer_emulator.photon_accounting.submit status
```

Twelve 32-core PBS jobs share one revision-pinned native build. They replay
three seeds × 48 redshifts × five cases, including the flat-slope reference.
Each case checks source, density, stock and reference identities, and scores
three closed models and the finite learned readout. The last worker writes
`reports/summary.json`, `reports/per_epoch.csv`, `reports/slope_order.csv`,
`reports/coeval_power.csv` and `reports/matched_power.csv` under
`/g/data/qp00/$USER/21cmfast_runs/pc_photon_accounting_L256_v2/<commit>/`.
The new output root preserves the previous campaign. Inspect the scientific pass
flags `continuous_ES_validation.passed` and `production_finite_validation.passed`
in the summary or the status command. Publication checks the scored native
neutral-field hashes against the replay records and the binary against the build
manifest. Each threshold pair must use the same archived sources, absorbers and
initial conditions as its coeval scores. The continuous ES flag checks the closed
inventory and local threshold experiments. The finite flag requires absolute paired slope errors at most 0.01,
with the observed direction and a resolved response for each resolved reference,
and at most 1% error in both raw and mean-normalized power on every occupied
primary shell. The 5% metrics below are also exported for comparison.
The finite learned Gadi run checks the actual stored production checkpoint
with SHA-256 starting `d23726b9`. Local finite tests use the frozen checkpoint
shipped in Git, starting `bfdabecce2`. The grid threshold for a strongly
neutral cell is $x_{\rm HI}>0.9$. Both precision and recall must reach 95%.
On snapshots with finite signal we test both raw and mean-normalized
$B=x_{\rm HI}(1+\delta)$ power in each selected primary shell at 5%. At
saturation we compare the endpoint and any remaining strong neutral cells.

## Data and reproduction

* [Original Gadi data and hashes](../budget_match/results_l256/README.md)
* [720-case accounting decomposition](observed_diagnosis.json)
* [Native resolution and slope controls](../../../tools/lagrangian_slope_controls.json)
* [14 archived source-field controls](archived_controls_results.json)
* [Nested native yield perturbations](observed_threshold_scan.json)
* [Direct finite-transport and learned perturbations](observed_finite_thresholds.json)
* [Paired floating-point readouts at the $z=6.1$ endpoint](observed_roundoff.json)
* [Seed 105242 endpoint reproduction](observed_endpoint.json)
* [Full-redshift finite learned results](verification/finite_history.json)
* [Science-resolution finite learned readout](finite_controls_N128_canonical.json)
* [Alternative neutral-fraction arithmetic on 12 science-resolution inputs](finite_controls_N128_remaining.json)
* [Per-coeval finite learned scores](verification/finite_history_cases.csv.gz)
* [Closed-model comparison across resolutions](verification/summary.json)

The default PBS path checks full coeval regeneration first. If the regenerated
initial density, escaped source, absorber capacity or stock neutral fraction has
a different hash, the code supplies the archived source and capacity directly to
the same compiled native C solver. This path verifies the archive and array hashes,
requires exact recovery of the float32 native density, and accepts a maximum
cellwise stock `xHI` difference of `8 * FLT_EPSILON` (9.54e-7 absolute).
The audit records the comparison that triggered this path, both stock hashes,
the maximum stock discrepancy and its `evidence_mode`. Scientific comparisons use
the archived stock field and the calibrated output at the exact archived inputs.
Solver, input validation and photon accounting errors propagate normally.

The native replay driver in `tools/validate_lagrangian_slope.py` reads the
checkout's C library and production input template. Pass `--save-fields` to
export the source, capacity and both native ionization grids. The
`local_score` module scores these arrays with finite transport and periodic
sharing. The `local_results` module reconstructs the per-redshift histories
and validates the complete seed/arm matrices. The `finite_history` module
rebuilds native emissivity directly and independently compares the finite
learned readout to transport across all redshifts.


## Apply the finite model to one native field

Run from the repository root. The native archive must contain the actual
escaped source counts `s` and available hydrogen `c` on the same grid.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.finite_learned \
  --native field.npz --z 7.5 --box 256 --threads 32 --output finite_pc.npz
```

The output includes the neutral fraction `xHI` and a JSON `audit` with
`emitted`, `absorbed`, `escaped`, `unprocessed` and `relative_ledger`.
The example uses the frozen, repository-distributed model. Pass
`--model /path/to/model.json` to use the Gadi production weights, which are
verified against their expected hash.

To reproduce the independent field comparison in a compiled checkout, use
`python3 -m research.pc_transfer_emulator.photon_accounting.run_local
--shared-library /path/to/native.so --work simulation --output verification
--include-fine --threads 3` on one command line.

[Run SCRIPT and C²-Ray on the same L256 photon and density fields](external_comparison.md).

## Late neutral structure versus tracing length

With the 48-case teacher-check run complete, submit all additional lengths from
the Gadi checkout:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_path_scan_gadi.sh submit
```

The scan uses the same archived 256 cMpc box, 128³ grid, three seeds, two
redshifts (6.4 and 6.5), and matched escaped photon budgets for the rising
and falling escape-fraction models. Angular sampling (96 directions) and
emission stepping (32 doses) are fixed. The source-centred tracing cube has
side length 1, 2, 3, 4, 6 or 8 times the box side. The distance to the exit
depends on direction. All lengths propagate through periodic repetitions of
the same matter and source fields at fixed redshift.

The run reuses the 24 archived 1L and 2L results at commit `66d64f0`. The
48 PBS jobs cover 3L, 4L, 6L and 8L. Photons accumulate and are counted in a
single copy of the periodic box. As a cross-check, both 3L jobs at seed
107031, z=6.4 first repeat the 2L calculation and compare its neutral mask,
spectrum and inventories to the archived explicit tiling. Each job requests
32 CPUs and checkpoints completed doses. Repeat `submit` to resume unfinished
cases following a walltime interruption.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_path_scan_gadi.sh status
bash research/pc_transfer_emulator/photon_accounting/run_path_scan_gadi.sh plot
```

The final worker produces the tables. Run `plot` after completion for the PDF.
The default output is
`/g/data/qp00/$USER/21cmfast_runs/pc_path_scan_L256_v1/<submitted commit>/`.

| File | Contents |
| --- | --- |
| `slope_response.csv` | Paired rising minus falling volume- and mass-weighted neutral fractions in percentage points at each length |
| `neutral_structure.csv` | Neutral fractions, counts of cells with xHI > 0.9, and photons crossing the boundary or left in flight |
| `path_comparisons.csv` | Pairwise mask overlap, precision, recall, IoU, and raw and mean-normalized power of B = xHI(1 + δ) |
| `summary.json` | Progress, complete-scan slope and field stability at the three longest lengths, and photon ledger |
| `path_scan.pdf` | Seed-resolved response curves and co-registered central slices of the strong-neutral mask |

The terminal check compares 4L–6L, 6L–8L **and** 4L–8L for each seed and
redshift. It tests changes in the signed volume response against 1 percentage
point, requires at least 95% strong-neutral mask precision and recall when
the masks are populated, checks the fully ionized endpoint, and applies a 5%
bound to raw and mean-normalized power in every primary shell with finite signal.
Responses with magnitude below 1 percentage point are labelled unresolved.
Stability measures sensitivity to the tracing boundary in this periodic volume.
To update an existing run's report after pulling this change, pass its directory
to `run_path_scan_gadi.sh status <existing-run-directory>`. This recomputes
the comparison tables from the stored fields without submitting simulations.

## Angular convergence at 8L

At z = 6.5, compare the six archived 8L fields at 96 directions against runs
at 384 directions. Each pair uses the same seed, escape-fraction slope, source
and density grids, photon budget and 32 emission doses. From the Gadi checkout:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_angular_gadi.sh submit
bash research/pc_transfer_emulator/photon_accounting/run_angular_gadi.sh status
```

The first command submits six PBS jobs (32 CPUs per job). Repeat it to resume
unfinished jobs from their dose checkpoints. The last worker writes
`/g/data/qp00/$USER/21cmfast_runs/pc_angular_checks_L256_v1/<submitted commit>/summary.json`.
The `fields` entries give the raw and mean-normalized power errors relative to
96 directions, together with precision, recall and IoU for the xHI > 0.9 mask.
The field check requires primary-shell power errors ≤5% wherever defined,
precision and recall ≥95% for populated masks, and matching fully ionized
endpoints. The `slopes` entries give the rising-minus-falling neutral fractions
at both angular resolutions. The paired volume response must change by at most
one percentage point for each seed.

To locate the grid cells responsible for the mask disagreement, run the
following command from the Gadi checkout:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_angular_gadi.sh morphology
```

It reads the six completed pairs from the angular run at `c11b5bf`, prints a
table by seed and slope, and writes `angular_morphology.json` alongside that
run's `summary.json`. An optional directory argument selects another completed
angular run. Each `only_96` or `only_384` entry measures distances from cells
unique to that mask to the nearest neutral cell in the other mask, using
periodic cell-centre distances. One grid spacing is 2 cMpc. The field-level
`within_one_fraction` uses all cells that changed classification as its denominator.
Islands are face-connected components of the full mask, joined across periodic
faces. A `no_overlap` island shares zero cells with the other mask. A
`distant` island also has every cell more than one grid spacing from the
other mask. The report gives both island counts and sizes in grid cells.

### Continuous neutral fractions from the final checkpoints

From the Gadi checkout, read all twelve 32-dose checkpoints and their matched
native hydrogen capacities:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_angular_gadi.sh xhi
```

The command selects the completed `c11b5bf` angular run by default and also
accepts an explicit angular run directory. It reconstructs each field in
double precision as `1 - ions/c`, verifies the input fingerprints, final dose,
photon inventory, stored means and masks, then compares all six pairs at
z = 6.5 and 8L. The files appear in `angular_xhi/` under that run directory.

| Output | Contents |
| --- | --- |
| `summary.json` | Full-field signed bias, MAE, RMS, absolute-difference histogram and quantiles. The same statistics are given for cells above 0.9 in both masks, only at 96, only at 384, or in neither. Also includes overlap at thresholds 0.85, 0.90 and 0.95. |
| `seed<seed>_<slope>.npz` | Three aligned 128³ float64 arrays per pair: `xHI_96`, `xHI_384`, and `delta_xHI = xHI_384 - xHI_96`. All cells are included, even those with identical values. |
| `island_107097_rising.json` | Both xHI values and their signed difference at each cell of the largest distant 96-only island and its external one-grid shell. Includes zero-based grid indices and separate island and shell summaries. |

Differences are in units of neutral fraction. The `unequal_cells` count uses exact
floating-point inequality; the histogram separates nonzero changes of at most
1e-6 from larger changes. A distant island has every cell more than one grid
spacing from the other mask. Island membership and shell neighbours use the
same periodic face connectivity as the morphology report.

### Independent neutral-island test at z = 6.5

The 256 cMpc study holds the 128³ grid, eight box lengths and 32 emission doses
fixed. The first calculation revisits the 48-cell 96-direction island in
seed 107097, rising. Its mean neutral fraction fell from 0.957 to 0.209 at
384 directions. All 48 cells became less neutral and 40 fell below xHI = 0.5.
The 1536-direction calculation measures the same 48 cells
and their original 110-cell shell, retaining the coordinates in the output.

| Sample | Independent seeds | Angles per source field | Use |
| --- | ---: | --- | --- |
| Historical focus | 1 | archived 96, 384 and new 1536 | Track the original island |
| Training | 4 | 96, 384 | Fit continuous neutral fractions for both escape-fraction slopes |
| Validation | 2 | 96, 384 | Select the frozen model or one of three corrections |
| Blind | 2 | 384, 1536 | Score the frozen and selected models for both slopes |

Every forecast uses only the native source and hydrogen-capacity grids.
The baseline uses the released angular dose network in `dose_network/l64_model.json`.
The three corrections predict a continuous residual with uniform weights,
upweighted strong-neutral cells, or additional weight on small stable islands.
The blind reference is the 1536-direction field. An island is a periodic,
face-connected component of cells with xHI > 0.9. A stable island overlaps its
coarser counterpart with IoU > 0.5. The report counts recovered stable islands,
predicted islands with zero reference overlap, and all predictions without an
IoU > 0.5 match. It records precision, recall and raw and normalized power
against the finer teacher. The nominal power tolerance is 5%. The paired
rising-minus-falling volume response uses a one-percentage-point tolerance.

From the Gadi checkout, start the campaign and monitor it in a persistent terminal:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_study_gadi.sh watch
```

This submits 33 transport jobs (five at 1536 directions) and one dependent
report job. Each allocation requests 32 CPUs, 128 GB and 24 hours. The monitor
reattaches to submitted jobs and resumes a walltime-limited transport after a
verified dose advance. Use `submit` to queue without a monitor or `status` to
inspect progress. A stopped monitor can be restarted with `watch`.

Outputs are under `/g/data/qp00/$USER/21cmfast_runs/pc_island_study_L256_v1/<commit>/`.
`convergence.json` appears when the historical focus finishes. The final
`study_results.md` summarizes the blind results. `study_model.json` contains
the validation-selected model, `blind.json` the field and island metrics, and
`blind_fields/` the per-grid forecasts. `summary.json` records completion
and the scientific pass criteria separately.

To reproduce the auxiliary 32 cMpc experiment on four synthetic 16³ native
fields using the compiled solver, run the following from the repository root:

```bash
python -m research.pc_transfer_emulator.photon_accounting.island_pilot --work /path/to/pilot --threads 2
```

The pilot fits two fields, selects among three models on a third and scores a
fourth against 1536 directions. Results are written to `pilot_summary.json`.
On its held-out realization, the selected island-weighted correction reduced
the full-field MAE from 0.07750 to 0.02736 and the number of zero-overlap
predictions from five to zero. It recovered two of four stable islands;
the frozen baseline recovered three. The correction's maximum raw and
normalized power errors were 10.52% and 14.08% across three primary shells.
The full output is available in [the pilot results](verification/island_pilot_N16.json).

### Revised model for stable neutral islands

The follow-up holds the strong-neutral threshold at xHI > 0.9. The candidates
are a directional illumination model, a periodic spatial decoder trained with
a power-spectrum loss, and a model that adjusts neutral odds to close the
photon budget. Each runs from the same native source and hydrogen fields.
Validation counts recovered stable islands and predictions with zero overlap.
It also checks the 95% grid precision/recall and 5% raw and normalized power
criteria. A model can improve recovery and still miss the power target.

The 32 cMpc experiment fits four independent fields, selects on two, and tests
against 384/1536-direction transport on three fresh seeds. The controls are
the frozen dose network, the previous two-seed correction, and that same
correction fitted to all four new-study training fields. No seed from the
previous blind result participates in the new experiment.

Validation selected the directional model. On the three blind fields it
recovered 21 of 22 angularly stable islands, compared with five from either
fit of the previous correction. Its four zero-overlap predictions were all
single cells. The original correction produced zero and its four-seed refit
produced one. Full-field MAE decreased from 0.03381 to 0.01493 against the
1536-direction reference. Pooled grid precision and recall were 93.37% and
96.69%. The maximum raw and normalized power errors were 6.84% and 7.40%;
two fields passed both 5% criteria. The revision did not satisfy all
promotion criteria.

The [per-seed blind measurements](verification/island_revision_N16/blind.json),
[validation choice](verification/island_revision_N16/lock.json),
[fitted forecast](verification/island_revision_N16/forecast.json), and
[matched 32 cMpc slices](verification/island_revision_N16/blind_slices.png)
are provided with this revision. Each figure row uses the slice containing the
most strongly neutral reference cells; all models use the same slice.

```bash
pkg=research.pc_transfer_emulator.photon_accounting
python -m "$pkg.island_generalization" --work "$labels" --threads 2
python -m "$pkg.island_revision_pilot" lock --work "$labels" --output "$out" --threads 2
python -m "$pkg.island_revision_pilot" blind --work "$labels" --output "$out" --threads 2
python -m "$pkg.island_revision_figure" --work "$labels" --output "$out" --figure "$out/blind_slices.png" --threads 2
```

Set `labels` to the label directory and `out` to a new output directory.
The lock records the fitted coefficients and validation results before reading
blind fields. Native-only inference uses the signed `forecast.json` bundle:

```bash
python -m "$pkg.island_revision_report" --bundle "$out/forecast.json" \
    --native native.npz --output prediction.npz --threads 2
```

To fit and score the revision on the 256 cMpc Gadi fields at z = 6.5:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_revision_gadi.sh start
```

This monitors the archived `d0d7e7e2` experiment and submits one new analysis.
It reuses all completed transports. If the parent study has never been submitted,
the command first starts its 33 transports and one report. The revision writes
`revision_results.md`, a signed model, per-field blind scores and original-island
measurements under `/g/data/qp00/$USER/21cmfast_runs/pc_island_revision_L256_v1/<commit>/`.

### Matched high-angle training and independent fluence tests

Both candidates forecast from escaped source photons and hydrogen atom counts
in each native cell. A grey angular calculation advances a ray when the cell
blocking it has absorbed its available atoms. Rays sharing an initial sequence
of cells are advanced together. This produces a trajectory of neutral fields
and a separate count of photons reaching the 8L boundary. Training learns a
finite-dose correction against the 1536-direction characteristic solver.

The transport candidate shifts the exposure at which the escape estimate is
read and learns a geometry-dependent correction to the grey neutral field.
The monotone candidate instead fits the spatial absorption as a function of
source normalization. The corrected boundary inventory determines the number
of photons available for absorption. Interpolation along the spatial trajectory
allocates that number to the grid cells. Each cell can absorb at most its
remaining atoms, and increasing the common source normalization can only
decrease its neutral fraction. Both candidates use the same validation fields.

The follow-up uses 1536-direction, 8L, 32-dose reference fields for training,
validation and testing. Their 384-direction counterparts identify stable
neutral islands. The four training seeds and two selection seeds are disjoint
from both three-seed test cohorts. The 5% power tolerance and 95%
strong-neutral grid thresholds are evaluated separately for each field. The
study also applies the following working targets to assess the additional
failure modes identified in the previous revision.

| Quantity | Field criterion |
| --- | --- |
| Real-space hydrogen power | Both raw and mean-normalized errors at most 5% on each measured nonzero shell through axial Nyquist. A zero-reference shell must have zero predicted power. |
| Strong neutral grid and islands | Both grid precision and recall at least 95% at xHI > 0.9; recover at least 95% of angularly stable islands by majority IoU and report zero predicted islands with no reference overlap. |
| Volume and mass means | Absolute bias at most 0.1 percentage point in each. |
| Unabsorbed photons | Predicted boundary plus pending photons within 5% of the reference, with an absolute tolerance floor of 1e-7 per hydrogen atom. |
| Photon ledger and endpoints | Relative photon residual at most 1e-9. Both fields must agree on the neutral endpoint and on ionization to the precision of the stored atom counts. |
| Response to uniform source scaling | No grid increases by more than 1e-9 across five ordered normalizations around the nominal value. Reducing the symmetric perturbation by 100 must shrink the largest response by at least 10, up to numerical tolerance. |
| Paired source redistribution | For the two source prescriptions, volume and mass contrasts within one percentage point of the reference and the same sign when the reference has magnitude at least one percentage point. |
| End-to-end time | Median new/previous runtime ratio at most one on genuinely distinct native inputs after warming compilation and common geometric data. |

The four training coevals also supply intermediate neutral fields at doses
24, 28, 30 and 31, with independent counts for photons that escaped or
remain in transit. These samples share the source distribution and the dose
size of their parent coeval. They constrain fluence dependence at fixed
redshift. The code reports the continuous errors and the angular reference's own
384-to-1536 field and power differences. Undefined fractional powers at a
fully ionized endpoint are recorded explicitly. For each cell the smallest
representable deficit below full ionization is computed from its own capacity
using `1 - nextafter(capacity, 0) / capacity`. A field entirely within one such
step has no numerically resolved neutral power. Its prediction must satisfy
the same grid-by-grid bound. The output retains both literal powers, ratios
and endpoint tests, including disagreements at this precision. The confirmation
cohort and the controlled redshift experiment are scored after the model
and numerical implementation have been locked.

The forecast predicts the total unabsorbed count. The reference records
boundary and pending photons separately. At 32 doses the accumulated pending
count is bounded by `1e-7 * min(emitted, atoms)` for the converged finite-path
reference. The reported escape interval uses that bound at the forecast's
predicted total. It does not estimate the uncertainty in that total.

For the small-grid experiment, the following commands generate the references,
fit the candidates and evaluate the locked forecast. The two controlled runs
use different seeds for development and evaluation.

```bash
pkg=research.pc_transfer_emulator.photon_accounting
python -m "$pkg.island_multifidelity_data" --work labels --threads 2
for arm in dense diffuse; do
    python -m "$pkg.island_v3_epochs" --work development_epochs --arm "$arm" --development --threads 2
    python -m "$pkg.island_v3_epochs" --work test_epochs --arm "$arm" --threads 2
done
python -m "$pkg.island_v3_pilot" lock --work labels --epoch-development development_epochs --output fit --threads 2
python -m "$pkg.island_v3_pilot" blind --work labels --output fit --threads 2
python -m "$pkg.island_v3_pilot" confirm --work labels --output fit --threads 2
python -m "$pkg.island_v3_pilot" epochs --work test_epochs --output fit --threads 2
python -m "$pkg.island_v3_report" --output fit
```

To evaluate the 256 cMpc native coevals on Gadi from the repository checkout:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_v3_gadi.sh history --seeds 2
```

This requests reference transport for 48 redshifts from 20 to 3, two
escape-fraction slopes and two angular orders, or 192 transports per new seed.
Twelve additional 1536-direction transports supply the late training and
selection labels. Completed ancestor work is reused. The rolling dispatcher
defaults to four concurrent jobs. Reference transports request 32 CPUs and
128 GB. Fitting, validation, native-input and scoring jobs request 16 CPUs and
64 GB. The walltime is 24 hours per allocation.
The `anchors` mode gives a smaller six-redshift test and `screen` gives a
model-only response check. Only the full reference history can certify coverage
of every requested coeval. The archived 48-grid island in 107097 rising and
its original shell are measured again after locking the model. To see
progress, per-epoch gate failures and that island's errors, run
`bash research/pc_transfer_emulator/photon_accounting/run_island_v3_gadi.sh status --mode history --seeds 2`.
New run directories are revision-specific.
