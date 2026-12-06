# Photon accounting across escape-fraction slopes

At fixed redshift and initial conditions we compare neutral hydrogen fields for
`ALPHA_ESC=+0.5` and `−0.5` at `log10(fesc10)=−1.22`. All contrasts below
are rising minus falling. The original arm fixes the photon yield. The matched
arm recomputes the two native emissivity grids with `POP2_ION` adjusted to
the flat-slope cumulative photon budget for that seed and redshift. The box is
256 cMpc. The L-INTEGRAL control uses ACG sources with recombinations, spin-temperature fluctuations and photoheating feedback switched off. Each redshift is an independent coeval with the same initial phases.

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

For the final $128^3$ finite learned readout, seed 107137 has four independent,
cell-by-cell comparisons at $z=7.5$. All four satisfy the core and both power
criteria, with zero false and missed strongly neutral cells and maximum
field MAE $3.86\times10^{-9}$. The volume contrast is +0.21169057 in the
original arm and −0.01489254 in the matched arm. The teacher gives the same
values to eight decimal places. The twelve-case report for the alternative
floating-point readout separately labels which comparisons have paired grids.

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
the two closed models and the finite learned readout. The last worker writes
`reports/summary.json`, `reports/per_epoch.csv`, `reports/slope_order.csv`,
`reports/coeval_power.csv` and `reports/matched_power.csv` under
`/g/data/qp00/$USER/21cmfast_runs/pc_photon_accounting_L256_v1/<commit>/`.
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
