# Predicting the neutral fraction near the end of reionization

The frozen candidate reduced the mean spatial error by **15.1%** on
54 previously unseen coevals. The number passing both spectra in all
measured shells rose from 22 to 28. Stable island recovery fell by two
and joint passes fell from nine to eight. **Retain the response model
as the control. The new model does not meet the full release criteria.**

[All 27 configurations](ISLAND_COMPETITION_MODELS.csv) ·
[Paired field scores](ISLAND_COMPETITION_PILOT.csv) ·
[Stable islands](ISLAND_COMPETITION_OBJECTS.csv) ·
[Independent results](ISLAND_COMPETITION_SUMMARY.json) ·
[Stress tests](ISLAND_COMPETITION_STRESS.json)

## Previously unseen fields

The two columns use the same 28 initial conditions. Each coeval carries
equal weight in mean errors and pass counts. Grid and object counts are
pooled. The previous 54-field comparison has entered the development set
and is distinct from the new 54 fields reported here.

| Metric | Response control | Selected graph |
| --- | ---: | ---: |
| Mean absolute neutral fraction error | 0.006988 | 0.005932 |
| Mean absolute neutral mass fraction error | 0.000309 | 0.000269 |
| Maximum absolute mass error | 0.001928 | 0.001492 |
| Both mean errors within 0.001 | 40/54 | 44/54 |
| Missed / spurious strong neutral grids | 144 / 99 | 132 / 69 |
| Grid precision and recall both at least 95% | 33/54 | 36/54 |
| Stable islands recovered | 172/180 | 170/180 |
| Spurious islands | 9 | 8 |
| Island recovery at least 95% with zero false islands | 44/54 | 42/54 |
| Primary raw power within 5% | 33/54 | 34/54 |
| Primary mean-normalized power within 5% | 37/54 | 44/54 |
| Both primary spectra within 5% | 30/54 | 33/54 |
| Both spectra within 5% in every measured shell | 22/54 | 28/54 |
| Unabsorbed inventory within tolerance | 24/54 | 24/54 |
| Endpoint consistency | 54/54 | 53/54 |
| Source response monotone and continuous | 54/54 | 54/54 |
| Paired source placement response | 26/26 | 26/26 |
| Largest paired response error in percentage points | 0.329 | 0.242 |
| All field and amplitude checks together | 9/54 | 8/54 |

Mean grid error decreased in 26 of the 28 ICs. A paired bootstrap of
10,000 samples, resampling ICs with both source prescriptions together,
gives a 95% percentile interval of 12.9–17.4% for the relative MAE
reduction. The corresponding interval for the change in primary pass
fraction is −1.9 to +13.2 percentage points. Four fields gained and one
lost the primary pass. On the separate 12-field transfer panel MAE fell
from 0.00548 to 0.00453, both primary spectra passed in eight fields
versus seven and joint passes stayed at three.

## Where the model fails

All 20 stable islands with at least eight cells were recovered by both
models. Singleton recovery changed from 117 to 116 of 123 and recovery
of two-to-seven-cell islands changed from 35 to 34 of 37. The selected
model recovered one additional singleton at z = 7. It lost two singleton
matches because the predicted connected components contained two and
120 cells. Both original grid centres remained above 0.9. The remaining
lost match was a two-cell island with one predicted cell below 0.9.
The IoU criterion is strictly greater than 0.5. The two singleton losses
account for the two previously successful fields that failed, while one
other field gained a joint pass.

For the ten z = 6.5 small boxes above one photon per H, the median
worst raw primary error fell from 49.7% to 37.7%. The normalized median
fell from 9.91% (ten defined) to 2.94% (nine defined). Neither model
passed the dual primary test in any of the ten. All ten selected
predictions fail the necessary mass condition. One reference has
mass fraction 8.25 × 10⁻¹⁷ at yield 1.020 and a prediction of zero.
The strict reference check still classifies the field as active. Its
undefined normalized spectrum and failed endpoint remain in the counts.
The 384-direction teacher itself passes both primary spectra in 36/54
comparisons with 1536 directions, a measure of reference sensitivity.

The maximum relative photon residual is 3.83 × 10⁻¹⁶ on the selected
54 predictions. Eight other source shapes with 130 amplitudes each
give a maximum of 1.09 × 10⁻¹³ with zero local cap excess and no
grid reversal above 10⁻⁹. Exact closure constrains the sum of absorbed
and unabsorbed photons. It still permits errors in their partition.

## Study design

We used all 126 previously examined fields for development. We compared 27
complete inference configurations, including the [response baseline](RESPONSE_PILOT.md).
Paired tests use the same native inputs, five source amplitudes, 32 relative
doses, eight box lengths and a 1536-direction reference. A separate
384-direction reference identifies stable islands by periodic six-face
connectivity and overlap. A strong grid cell has \(x_{\rm HI}>0.9\).
The 5% primary test applies to **both** the raw and mean-normalized
power of \(B=\rho_{\rm H}x_{\rm HI}\) in every measurable primary shell.
The joint field criterion also tests all measured shells, the global
fractions, the neutral mask, island recovery with zero false islands,
photon inventory, accounting, endpoints and local source response. Fully
ionized numerical endpoints have their own test.

We required lower development MAE, no increase in mean absolute mass
error or false and missed counts, no loss of recovered islands, no
decline in any aggregate field gate or paired placement count, and valid
accounting and source response. We ranked the 15 eligible configurations
by joint passes, primary passes, all-shell passes, then MAE.
The pooled graph passed 35 fields but raised the false-island count from
17 to 21. The selected model passed 33 and retained 17 false islands.
This rule allows a loss on individual fields. For example, across the
24 adjacent history steps the largest volume error rose from 0.090 to
0.107 percentage points.

We saved the [selection and development results](ISLAND_COMPETITION_SELECTION.json)
before scoring the two new panels. The selection file has SHA-256
~~~
c64d12244f0e4519e80d97f6685727c9aa1b7940a79f7715d380c8973a08ff86
~~~
The independent sample contains 28 new initial conditions, 26 matched
dense and diffuse pairs and two larger cubes. The first 42 fields span
redshifts 6.5, 7, 8 and 9. The 12 transfer fields use 6.4, 6.6, 7.5 and
10. Cell size is 2 cMpc in both the 8³ and 16³ volumes. These are
controlled source placements. The physical rising and falling escape
fraction prescriptions are tested in the separate L256 campaign.
All models and all predictions on both panels are checked against their
digests before any reference is opened for scoring. Comparisons between
alternatives on these new fields are descriptive. The selected model
remains fixed.

## What changed

The ordered decoder reconstructs the entire source-rescaling curve from
the photon and hydrogen grids. At a given yield \(E\) in photons per H,
let \(R\) denote unabsorbed photons per H and \(M\) denote the neutral
mass fraction. Conservation fixes \(M=1-E+R\). The selected
**guard_extended_inverse_tail** model combines four changes.

1. The inverse inventory estimates a parametric curve in
   \(R^{0.15}-M^{0.15}\) and \(\log(R^{0.15}+M^{0.15})\) with a kernel
   conditioned on the native source distribution and four fixed CNN
   probes. The ordered curve enforces nondecreasing absorption and
   unabsorbed photons. The calibration is confined to supported geometries.
2. Four directional graph layers pass learned messages between opposing
   faces of neighbouring grids, retaining a 32-component hidden state
   and eight channels per face. Shared weights and pooling respect the
   symmetries of the cube. A SiLU readout predicts the correction in
   neutral log odds. A common shift restores mass within local caps.
   The training uses 36,000 AdamW updates, cosine decay from 0.003,
   the predicted inventory for input features, and extra sampling of
   full-dose fields. The true mass enters only the training loss.
   Alternative runs used pooling alone, an axial covariance and
   backward-message term, or a conditional training proposal.
3. The boundary correction blends already projected predictions near
   0.9 and models isolated peaks with a shared-face encoder. The
   continuous field is the only prediction. No threshold mask is
   replaced by reference values.
4. A Gauss–Newton residual learned from the ordered training predictions
   uses Fourier bands of the prediction itself. Below \(M=0.01\)
   its strength grows smoothly as \((1-t)^2(1+2t)\), with
   \(t=(M/0.01)^2\). The calibration is specific to the 8³, 16 cMpc,
   \(z=6.5\) training geometry. It leaves the strong neutral part of
   each proposal unchanged before dose ordering and interpolation.

No angular transfer, measured mass, reference spectra, seed or arm
identifier are required at inference. The spectral study uses the
density-weighted neutral field and does not model a separate spin
temperature or peculiar velocity effect.

## Inventory study

We generated 96 more 1536-direction training trajectories from 48 new
seeds, each with two source placements. Each of the 960 nonzero prefixes
passed its ledger test, with maximum relative residual \(3.30\times10^{-14}\).
For the four inventory laws we first used the previous 224 late fields
and evaluated the 96 extra fields before adding them to the training
set. The development experiments then used all 320 late fields.
The spatial models share a separate fixed backbone.

In 60 grouped folds we withheld every exposure and both arms of a
given initial condition together. The 264 held-out rows exclude the ICs
already seen by the backbone. The following power column counts fields
satisfying the **necessary mass condition** for both primary spectra,
\(\lvert M^2-M_{\rm ref}^2\rvert/(M^2+M_{\rm ref}^2)\le 0.05\).
It does not measure the accuracy of the spatial distribution.

| Inventory | Mean absolute mass error | Mass compatible | Compatible above one photon/H | Reserve passes |
| --- | ---: | ---: | ---: | ---: |
| Survival width | 0.000394 | 159/262 | 27/118 | 122/264 |
| Product | 0.000403 | 155/262 | 22/118 | 121/264 |
| Competing absorbers | 0.000339 | 167/262 | 35/118 | 126/264 |
| Inverse curve | 0.000320 | 166/262 | 28/118 | 132/264 |

The inverse curve reduces the overall absolute error, while the competing
absorber model retains more mass-compatible late fields. The
[scalar diagnostics](ISLAND_INVENTORY_COMPARISON.json) also give the
96-field comparison and the common-data development ablation.

## Gadi validation

Run from a persistent terminal at the root of the pinned checkout.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh competition-candidate
~~~

The foreground controller submits PBS jobs and checks small receipts.
It probes each task family, allows up to 32 outstanding jobs, issues no
deletions, and uses no PBS dependency chain. Interrupting the controller
leaves already submitted jobs alone. Running the same command at the
same revision resumes a disconnected controller. Use a second terminal
for progress.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh competition-status
~~~

Use competition-retry only after fixing the cause of a stopped campaign.
The output directory is

~~~
/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/competition-candidate/
~~~

Inspect adopted.json, competition.json and summary.json. Read
full_release_passed separately from task completion. The controller
prefers authenticated prior response or geometry checkpoints and
prepares missing inputs inside PBS. Adoption requests 8 CPUs and 64 GB.
Per-field comparisons request 8 CPUs and 48 GB. Native transport jobs
keep their prior CPU allocation.

At 128³ the six available native training trajectories come from
three ICs and two physical slopes, with stages 8, 16, 24 and 32. They lack
the bracketing data for the small-box inventory and Fourier corrections.
We retain the matched L256 inventory. We refit a compact three-layer
graph using complete receptive-field halos, directly on L256 data.
For each fit we hold out both arms of one training seed, comparing
pooling, directional and axial messages, each with and without
the boundary blend. This is internal selection for the added graph
on a shared backbone. An unselected graph reuses the unchanged response
and cannot pass promotion. Independent scoring covers 206 coevals
from z = 20 to 3, both physical slopes and the original focus regions.
No L256 results are included in this report.

## Small-box reproduction

Use a compute allocation. Follow [the response setup](RESPONSE_PILOT.md)
through training and reference preparation. The small-field graph fit
also needs CPU PyTorch 2.8. The independent NumPy implementation is
used for all prediction and L256 training. Existing checkpoints
must match the current forecast implementation. Start a fresh output
directory after changing inference code.

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg=research.pc_transfer_emulator.photon_accounting
python -m "$pkg.island_geometry_data" prepare --split ensemble6 --data "$WORK/ensemble6"
for panel in spectrum_v6 transfer_v6; do
    python -m "$pkg.island_distilled_score" prepare --panel "$panel" --references "$WORK/refs/$panel"
done
python -m "$pkg.island_competition_cv" --expanded --control "$WORK/response/geometry.json" \
    --data "$WORK" --out "$WORK/cv6" --development "$WORK/response/ISLAND_OVERLAP_PILOT.csv"
out="$WORK/competition"
mkdir "$out"
cp "$WORK/response/response.json" "$out/"
run=("$pkg.island_competition_pilot" --output "$out")
models=(response pool straight axial predicted extended front guard guard_predicted guard_extended)
for name in response guard_extended guard_predicted; do
    for law in survival product competition inverse; do models+=("$name"_"$law"); done
done
models+=(guard_predicted_tail guard_extended_competition_tail guard_predicted_competition_tail)
models+=(guard_extended_inverse_tail guard_predicted_inverse_tail)
python -m "${run[@]}" fit --data "$WORK" --model "${models[@]:1}"
for panel in structure endpoints blind epochs confirmation prospective_v2 history_v2 response_v3 confirmation_v4 power_v5; do
    python -m "${run[@]}" freeze --panel "$panel" --model "${models[@]}"
done
python -m "${run[@]}" development --data "$WORK/refs" --model "${models[@]}"
python -m "${run[@]}" lock --model "${models[@]}"
for panel in spectrum_v6 transfer_v6; do
    python -m "${run[@]}" freeze --panel "$panel" --model "${models[@]}"
done
python -m "${run[@]}" score --data "$WORK/refs"
python -m "${run[@]}" stress --model response guard_extended_inverse_tail
~~~
