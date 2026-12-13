# Neutral-field calibration and validation on Gadi

## Paired 8L arrival-order experiment

See [the development log](PRIORITY_DEVELOPMENT.md) for the model, small-box
results and controls. The native test reuses the immutable ordered and refined
campaigns at `74d301a` and `69ada70`. It trains on two paired seeds and holds
both slopes of the third seed out in each fold. The launcher submits a
single PBS job with 32 CPUs, 64 GB, an eight-hour limit, no dependencies
and email disabled. Source-only proposal
caches are kept under the new commit and checked on restart.

```bash
export PC_STATIC_PROJECT=PROJECT
export PC_STATIC_RUNS=RUNS
script=research/pc_transfer_emulator/photon_accounting/run_static_gadi.sh
bash "$script" plan-priority
bash "$script" submit-priority
bash "$script" status-priority
D="$PC_STATIC_RUNS/pc_static_priority_L256_8L_v1/$(git rev-parse HEAD)"
cat "$D/overview.txt" "$D/by_slope.txt" "$D/topology.txt" "$D/crossings.txt"
```

Here PROJECT is the allocation and RUNS is the common parent of the
original campaigns. The crossing report separates the two margins to
0.9 from the absolute xHI error. The 96-direction teacher is used for
scoring stable islands only. A model passing this test still needs
independent redshifts and ICs before use beyond this configuration.

## Paired 8L topology test at redshift 6.5

Run `submit-topology` after the ordered study at `74d301a` and the refinement
at `69ada70` have completed. The launcher verifies both campaigns before
submitting one 32-CPU PBS job. It reads the saved features and weights
without recomputing the angular encodings. Replace PROJECT with the
allocation code and RUNS with the common parent of both campaign folders.

```bash
export PC_STATIC_PROJECT=PROJECT
export PC_STATIC_RUNS=RUNS
script=research/pc_transfer_emulator/photon_accounting/run_static_gadi.sh
bash "$script" plan-topology
bash "$script" submit-topology
bash "$script" status-topology
D="$PC_STATIC_RUNS/pc_static_topology_L256_8L_v1/$(git rev-parse HEAD)"
cat "$D/overview.txt" "$D/topology.txt" "$D/margins.txt"
```

Each fold holds out both escape-fraction slopes of one initial condition.
The two other initial conditions provide the four fine training fields.
The 96-direction teacher enters only the stability evaluation. The two
dual readouts use a separate 96-direction *static source encoding*,
which adds a second encoding cost on new inputs.

| Readout | Operation |
| --- | --- |
| boundary38 | Replay the frozen refinement and check its MAE and reserve against the archive. |
| local384 | Fit a regularized residual to continuous xHI and classification at 0.9, including isolated centres. |
| star384 | Add a joint loss for a neutral centre with six non-neutral periodic faces. |
| starDual | Add contrasts between the 96- and 384-direction static encodings. |
| supportDual | Reuse starDual weights and attenuate negative updates at sites the 96-direction static encoding predicts are neutral. |

The new readouts use half the local correction within a smooth window,
with a maximum change of 0.03 in xHI before mass projection. Each prediction
retains the boundary model's reserve and the 1.5% power guard relative to a
same-mass static anchor. The independent 5% comparison to teacher power
is evaluated after projection. No islands are deleted during scoring.

A stable reference island has a unique 96-direction teacher match with IoU
strictly above 0.5. Recovery requires the same overlap with a predicted
component. The object criterion requires at least 95% stable recovery and
zero false islands in **each** field. A miss or a false island has no
overlap. An attached singleton has its centre in a larger prediction. A
detached singleton is predicted alone within a larger reference object.

* `topology.txt` lists these counts, the per-field shortfall to 95%, and
  failures for structures with at least eight grids.
* `margins.txt` reports fixed and newly misclassified grids relative to
  boundary38. It separates small and large absolute xHI errors on the
  singleton centre or on the most neutral face responsible for a changed link.
* `by_slope.txt` separates both slopes. `summary.json` includes all paired
  scores and diagnostics. Check `aggregate` for these six fields. The
  experiment does not establish full-redshift performance.

To repeat the independent synthetic controls on a compute host, use
single-threaded BLAS and the repository environment. The 32³ periodic
fields use two source concentrations at 64 cMpc with approximate sparse
references. These labels do not represent a physical escape-fraction slope.

```python
from pathlib import Path
from research.pc_transfer_emulator.photon_accounting.island_ordered_control import run

for name, confirm in [("controls48", False), ("confirmation24", True)]:
    run(Path(name), training_energy=0.9551535, topology=True, confirmation=confirm)
```

## Earlier paired experiments

For the earlier response trial, see the [response model, evidence and PBS commands](RESPONSE_PILOT.md). Start it with `response-candidate` and inspect it with `response-status`.

For the previous neural candidate, see the [pilot results and Gadi instructions](ORDERED_DOSE_PILOT.md). Use `spatial-candidate` for a separate run with bounded submission and no PBS dependency chains.

## Earlier campaigns

From the repository root, run the following inside a persistent login session.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_research_gadi.sh all
```

The driver creates pinned Git worktrees, completes or reuses the original two-seed reference campaign, fits the spatial correction on training coevals, and compares three forecasts on the same native inputs. Each forecast receives the photon source, hydrogen capacity and coeval geometry. The additional fit estimates the continuous neutral fraction using the local illumination history and its neighbours. It retains the parent model's predicted unabsorbed inventory. The driver also compares 8, 12 and 16 box lengths for the historical seed at redshift 6.5 using matched 384- and 1536-direction controls. The `all` action adds two finite-pulse transport audits on the historical 8L fields, one for each escape-fraction slope. Their results are written to `pc_sparse_focal_L256/<successor-commit>/summary.json`. Use `run` for the emulator campaign alone.

Inspect progress from a second login session.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_research_gadi.sh status
```

The output directory is printed by the driver. Under the default run root it is `pc_island_front_L256/<parent-commit>/<successor-commit>/`. The signed `summary.json` lists missing fields, failed gates, timing, the rising-minus-falling volume and mass responses, and adjacent-redshift changes. `8L/historical_seed107097_rising_z6.5.json` reports the original island and shell coordinates with the reference and emulator values at each grid cell. Individual path comparisons use `path12_rising.json`, `path16_rising.json` and their falling counterparts. Completion refers to evaluated cases. The scientific decision is recorded separately in `all_measured_requirements_pass`.

The reference solver tracks escaped and pending photons separately. The fast model predicts their sum. A small closure residual and an accurate prediction for that sum are evaluated independently. Stable-island recovery uses the 384- and 1536-direction references, six-connected periodic components above `xHI > 0.9`, and a strict majority-overlap criterion. An opt-in finite-pulse reference is available with `python -m research.pc_transfer_emulator.photon_accounting.island_sparse_pulse_audit --help`.

## Compare photon pulses on the historical coevals

```bash
bash research/pc_transfer_emulator/photon_accounting/run_island_extended_gadi.sh run
```

This command reuses the full-history and finite-pulse runs at `b18004fc`. It then runs two diagnostics on both source slopes of seed 107097 at redshift 6.5. Use `status` in place of `run` to locate the outputs.

- The fixed-fluence experiment uses the same number of photons per pulse at every source amplitude. It follows one monotone neutral-atom trajectory and interpolates the field and photon counts between consecutive pulses. It preserves the fitted pivot of 0.87 photons per H and uses 32 pulses per pivot. The reference uses 32 equal pulses at each query's own total yield. These discretizations can give different neutral fields. The output root is `pc_fixed_fluence_focal_L256`.
- The independent dose convergence experiment reuses the 1536-direction, 32-dose reference and compares it with 64 doses on the same field. The extended driver continues to 128 and then 256 doses only for an arm whose preceding change in total unabsorbed photons per H exceeds the larger of `1e-7` and 5% of the finer value. It reports escaped and pending photons separately. The output root is `pc_teacher_dose_convergence_L256`.

The fixed-fluence experiment also accepts native source and capacity arrays directly. See `python -m research.pc_transfer_emulator.photon_accounting.island_monotone_cli --help` for the supplied source multipliers, path lengths, output directory and restart options.

## Native-input neural emulator

The fitted emulator predicts continuous neutral fractions from the emitted photon grid `s`, hydrogen capacity grid `c`, redshift, box side in cMpc and maximum path in box lengths. A periodic residual CNN predicts the spatial field. A second head estimates the combined number of escaped and pending photons per hydrogen atom. The output is bounded and adjusted to the predicted mass-weighted neutral fraction. Inference requires only the JSON weights and the native arrays. Angular and finite-pulse transport supply offline training labels and independent validation fields.

To forecast a coeval from a trained checkpoint:

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_distilled_emulator \
    --model emulator.json --input native.npz --output forecast.npz \
    --box-len 256 --redshift 6.5 --periods 8
```

The output NPZ contains `xHI` and a JSON scalar `diagnostics` with the predicted unabsorbed photon inventory, measured mass and volume fractions, and ledger residual. The small-box pilot and Gadi-calibrated weights are distinct models.

The full Gadi comparison with the previous angular-feature emulator uses both source slopes through both 48-redshift histories. Extra training redshifts use an original training seed. The output root defaults to `/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/`. The report records separate errors for spectra, islands, photon inventory, the response to changing source intensity, and the paired rising-minus-falling escape-fraction response.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh run
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh status
```

For an eight-field late-time comparison on an existing reference campaign, use `quick` and `quick-status`. To fit directly from prepared training files, `island_distilled_data` can build and authenticate manifests and `island_distilled_train` exports both heads to a single checkpoint. Additional approximate labels can be supplied for just the spatial head.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_distilled_train \
    --calibration train/manifest.json --field-only pretrain/manifest.json \
    --output emulator.json
```

### Fit the emulator on Gadi

From a Gadi login shell submit the following to obtain an independently usable model from the four registered training seeds at redshift 6.5.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh train
```

This command reuses matched training inputs and 1536-direction checkpoints case by case. PBS computes missing training labels, fits both heads, writes `train/emulator.json`, and predicts an example on the worker. `train-status` prints the PBS fit job ID or the completed model path. The default run root is `/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/`. The shell locates the Gadi runtime through the previous training or angular campaign. A standalone installation can set `PC_DISTILLED_RUNTIME` to the native runtime directory containing `runtime.env`, `python_path.txt`, `compiler_path.txt` and `native_source_path.txt`.

To queue a compute-node prediction, supply an NPZ containing `s` and `c` (or `source` and `capacity`). The final three arguments are redshift, box length in cMpc, and propagation length in box periods.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh predict native.npz forecast.npz 6.5 256 8
```

`PC_DISTILLED_MODEL` can point to another fitted checkpoint. The output NPZ contains `xHI` and its photon-budget diagnostics.

### Fit the optional small-island correction

`island_topology_readout` learns a spatial correction on separate calibration seeds while keeping the parent CNN and photon inventory fixed. It uses opposing neighbourhoods and gives small connected neutral components extra training weight. The composite JSON contains both the parent weights and the fitted correction. Calibration seeds must be disjoint from the parent fits. Reserve independent seeds for evaluation.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_topology_readout fit \
    --model emulator.json --calibration extra_train/manifest.json --output composite.json
python3 -m research.pc_transfer_emulator.photon_accounting.island_topology_readout predict \
    --model composite.json --input native.npz --output forecast.npz \
    --box-len 256 --redshift 6.5 --periods 8
```

### Resolve errors by island size and wavenumber

Run this command on the directory containing the signed Gadi `scores/` records. The report counts stable, recovered, missed and spurious islands. New coeval scores store exact connected-component sizes in grid cells. Existing scores retain the five original size ranges.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_scale_diagnostics \
    --campaign "$campaign" --method distilled --k-edges 0.5 1.0 \
    --output "$campaign/scale_report.json"
```

The spectrum uses the density-weighted neutral field. The band edges are in inverse cMpc. Each field-shell contributes once. Undefined relative errors are counted separately, including completed-ionization references. The summary also reports the median and mean of the worst defined shell error per field, and the 384-direction reference compared with the 1536-direction reference.

### Offline training on intermediate neutral fields

A training trajectory records the native photon and hydrogen grids and their neutral fraction after 0, 4, 8, 12, 16, 20, 24, 28, 30, 31 and 32 equal emission steps. On a compute node with the native runtime, generate a labelled training record from one coeval and index the resulting records. Replace the example seed with the seed that generated the input.

```bash
python3 -m research.pc_transfer_emulator.photon_accounting.island_trajectory_data native \
    --input native.npz --work checkpoints/1295033862_rising \
    --output train/records/1295033862_rising.npz --seed 1295033862 --arm rising \
    --redshift 6.5 --box-len 256 --periods 8 --directions 1536 --threads 32
python3 -m research.pc_transfer_emulator.photon_accounting.island_trajectory_data index --root train
```

Use a separate checkpoint directory for each native input and geometry. The `gadi` subcommand imports available signed prefixes on a registered training seed from an existing Gadi archive. The `sparse` subcommand produces approximate training trajectories. Each record retains its reference method and actual exposure steps. The trainer can verify record checksums, the allowed training seeds, monotone neutral counts and photon balance at each saved step.

### Replay the additional native validation panels

The `structure` panel contains two independent 16³ coevals at emitted photons per H of 0.87 and three matched 8³ dense/diffuse pairs at 0.83, 0.90 and 1.12. The separate `endpoints` panel has two 8³ pairs at 1.005 and 1.04. Each native reference runs 32 doses with an eight-period path. Coarse and fine angular orders are 384 and 1536. Freeze forecasts at the five emission amplitudes before comparing against the references.

```bash
module=research.pc_transfer_emulator.photon_accounting.island_distilled_score
for panel in structure endpoints; do
    receipt=$(python3 -m "$module" freeze --panel "$panel" \
        --predictor "${PC_PREDICTOR:-native}" --model "$PC_DISTILLED_MODEL" \
        --output "$PWD/forecasts") || break
    python3 -m "$module" prepare --panel "$panel" \
        --references "$PWD/native/$panel" --threads "${PBS_NCPUS:-1}" || break
    python3 -m "$module" score --references "$PWD/native/$panel" \
        --forecast "$receipt" --output "$PWD/${panel}_score.json" || break
done
```

`prepare` resumes authenticated checkpoints. To distribute work across compute jobs, pass one panel case with `--case` and one angular order with `--directions`. Existing eight-case runs use the default `legacy` panel. For a trajectory checkpoint set `PC_PREDICTOR=trajectory` and `PC_DISTILLED_MODEL` to its JSON path.


### Fit and validate the four-stage native emulator on Gadi

From the Git checkout, the following command fits the selected directional neural trajectory and compares its frozen weights with its parent CNN and the former front model on 206 test cases spanning paired slope arms, redshift histories and path lengths. Successive epochs and path variations share initial conditions. The two native input arrays are sufficient at inference.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh spatial-submit
```

The submission command returns the final PBS report job ID and output path once the dependency graph has been queued. You can disconnect at that point. The login process reads manifests and schedules jobs. Workers generate missing references, train, predict and calculate statistics. PBS holds dependent jobs until the requisite inputs have been produced. Each missing coeval has its own scoring job. It depends on its fitted model and its own reference fields. Seed histories and the two angular orders can run concurrently. PBS chooses how many ready jobs run. To impose a smaller limit on the newly submitted reference jobs, set `PC_SPATIAL_REFERENCE_LANES` to a positive integer. Previously queued four-epoch score jobs are reused. The status command reads job and score-file metadata once.

If the client loses the final `qsub` reply, rerun `spatial-submit` from the same checkout and output root. The launcher looks up the previous report by its PBS name, reconnects to active scoring jobs and skips fields with saved scores. A new full report uses dependency groups of at most 24 jobs. The returned `Result` path points to the campaign's original output directory.

If a failed prerequisite triggers a series of PBS dependency deletions, use the full spatial campaign directory printed by the launcher:

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh spatial-reset /path/to/existing/spatial
```

This records prior failures in `pbs_reset_*.json`, cancels both current and superseded allocations identified by the campaign, and waits for consumers to leave the queue before cancelling producers. Producers serving jobs outside the campaign are retained. The controller then uses the registered inputs and completed checkpoints. It submits one pilot per job family and releases further workers in parallel after their inputs exist. A worker failure with a missing output stops submission and records the job ID and log in `recovery_state.json`.

The command stays in the foreground until the report completes. For a detachable controller, run it in a Gadi persistent session. Repeating the command after a disconnect reconnects to staged jobs. In a second terminal, `spatial-status` prints the recorded state and score count.

```bash
qstat -u "$USER"
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh spatial-status
```

At inference, the parent CNN predicts the field and unabsorbed inventory at four cumulative source exposures. A shared two-layer ReLU network (64 and 32 hidden units) updates the continuous neutral fraction using the previous field and its directional neighbourhood. Each update enforces the predicted hydrogen-weighted neutral mass. The final spectral correction fits the raw shell response of the density-weighted neutral field on separate training seeds and preserves both mass and the predicted per-grid `xHI > 0.9` classification. Agreement of the photon ledger therefore tests accounting, while the reference reserve and endpoint comparisons independently test how much gas the emulator leaves neutral.

If a spatial campaign from `a933040` has already started, this scheduler update reconnects to its jobs and reuses the original output directory. The submission prints the actual path. For training and a native example alone, use `train-spatial`. Both commands train the CNN and trajectory on three registered seeds with both slope arms at redshift 6.5. The fourth training seed supplies two independent full-exposure targets for spectral calibration. The job verifies the native 1536-direction neutral fields at 8, 16, 24 and 32 of 32 equal exposure steps. It reads matching stage archives first, reconstructs missing prefixes with the original dose size up to the last required early exposure, and verifies photon balance at every saved stage. A newly generated nominal reference retains the intermediate labels in its first run. Each standalone fit can reuse available native coevals and signed nominal labels from the earlier production fit.

Under `pc_distilled_emulator_L256/<commit>/spatial/train/`, `emulator.json` holds the parent CNN, `trajectory_uncalibrated.json` holds the spatial trajectory, `trajectory.json` holds the deployable calibrated model and `example_xHI.npz` contains a forecast. The full comparison copies the exact parent and calibrated weights into `spatial/`, checks their digests and writes `spatial/summary.json` and individual `spatial/scores/*.json` files. Use `spatial-train-status` for training, `spatial-status` for the full comparison, or `spatial-quick` to score the same fit on eight redshift-6.5 fields.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh spatial-predict native.npz forecast.npz 6.5 256 8
```

## Local small-box screening and native reference checks

For a quick training run, use a new output directory and choose unused
test ICs. This example crops to 16³, keeps both concentrations of each IC
together, trains on ICs 16–19 and tests ICs 190–192.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.pc_transfer_emulator.photon_accounting.island_priority_control \
    check190 --workers 2 --pilot 16 --pilot-steps 300 --external-start 190 --external-count 3
cat check190/pilot_190/overview.txt
```

Pilot weights are saved as `pilot_model.json`. The standard control
experiment trains on 32³ and uses different update counts. See the
[development log](PRIORITY_DEVELOPMENT.md) for its exact command and the
independent native checks. The pilot, control and native experiments all
use artificial concentrations. Only the Gadi L256 experiment here uses
the two physical source prescriptions.

## Activation model controls

The activation model updates downstream connections at most once per
site. It compares the 3% cut and the all-emitter graph with and without
an NN. For a local 8³ smoke test start in the repository root.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
python -m research.pc_transfer_emulator.photon_accounting.island_event_control \
    check260 --start 260 --count 3 --dimension 8 --steps 300 --workers 2
cat check260/activation_260/overview.txt
~~~

Use a new directory for each run. The output includes activation_model.json,
config.json and a summary.json under the named panel. The weights are for
the specified synthetic training set. For 2 cMpc grids at z=6.5, use
`island_event_model.predict(head, source, capacity, mode="eventAllNet")`
to return the neutral fraction and photon ledger. See the
[development log](PRIORITY_DEVELOPMENT.md) for the 32³ settings,
untrained controls and known limitations. This path does not submit jobs.

A frozen synthetic 32³ fit is included for local use. In the repository
root, with photon and hydrogen arrays named source and capacity, run

~~~python
import json
from pathlib import Path
from research.pc_transfer_emulator.photon_accounting import island_event_model as net

path = Path(net.__file__).with_name("activation_32_z65.json")
head = json.loads(path.read_text())
xhi, ledger = net.predict(head, source, capacity, mode="eventAllBlend")
~~~

The input must describe z=6.5 and 2 cMpc grids under the 8L, 32-exposure
convention. The graph can be memory intensive for 128³. These synthetic
weights have not been qualified on the three physical Gadi IC pairs.
