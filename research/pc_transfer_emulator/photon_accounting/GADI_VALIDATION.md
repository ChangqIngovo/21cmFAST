# Full neutral-island validation on Gadi

Use the clean `research/pc-photon-accounting` checkout with the existing
`qp00` L256 archives under `/g/data/qp00/$USER/21cmfast_runs`.
From the repository root run

```bash
bash research/pc_transfer_emulator/photon_accounting/run_validation_gadi.sh run
```

This is a large campaign. The controller keeps up to **eight** independent
normal-queue jobs in flight. Each requests 32 CPUs, 128 GB RAM, 8 GB jobfs
and 24 h. Use `run --lanes 4` to lower concurrency. The lane limit bounds
concurrency, not total service units. With the historical 6.4 and 6.5
references intact, the matrix needs **558 additional 8L native fields**
(276 at 96 directions, 282 at 384). The 288 sets of seven float64 predictions
alone require 31.5 GiB and the 558 additional 128³ float64 checkpoints
take 8.72 GiB before compression. Allow extra space for temporary files,
diagnostics, logs and synthetic controls. No measured Gadi runtime is assumed.

## Running and recovery

Keep the foreground controller connected for automatic renewal. It reads
manifests, submits jobs, checks queue state every three minutes, and prints
progress. The PBS workers run all numerical work, including report generation.
An interrupted controller leaves current jobs alone. Run the same command
again to reconnect to this revision. Commands from the same checkout include

```bash
v=research/pc_transfer_emulator/photon_accounting/run_validation_gadi.sh
bash "$v" status
bash "$v" plan
```

- `plan` checks provenance and presence of all physical inputs without
  submitting. `submit` launches one wave and returns immediately.
- Each job reads a git archive pinned to the submitted revision and uses the
  runtime of the original matched simulation. It claims one paired case at a
  time. Two child processes independently forecast the two physical arms.
  The native solver uses up to 30 other threads. A missing historical result
  can be regenerated only in the new directory. A corrupt receipt fails.
- Workers checkpoint native exposures and stop accepting new work at 22 h.
  The controller replaces cleanly stopped workers while cases remain. The
  queue uses no dependencies or deletion commands. Mail is set to `-m n`.
- A failed scientific criterion is saved and does not halt the sweep.
  Execution failures stop new admissions. Check `failures/`, `logs/` and
  `jobs.json`. After resolving the cause and waiting for all workers to end,
  `bash "$v" retry` archives failure markers and restarts unfinished cases.
  A missing qsub reply triggers an owner and job name lookup. Only an
  explicit `retry` can retire an unresolved attempt, after two successful
  empty selections five seconds apart. A live match is reattached. A
  failed, malformed or ambiguous query stops submission. The controller
  retains the original entry in `jobs.json`.
- To recover an existing campaign after a controller update, use its
  absolute directory, e.g. `bash "$v" retry --work "$D"`. Keep using
  `--work "$D"` for that campaign on subsequent calls. The launcher checks
  the ancestor commit and manifest and submits the original PBS script
  and numerical code. Omitting the directory selects HEAD's own campaign.
- Running `status --work /absolute/path/to/revision` after switching versions
  reads an earlier campaign. Status displays the most recent published
  summary, which may lag individual atomic results.

## Frozen design

The primary test comprises three physical ICs (107031, 107097, 107137)
at all 48 matched redshifts from 20 to 3, including the fine late grid.
Each L256 box has 128³ grids and a 2 cMpc spacing. Both arms use the
same initial density and the photon budget of the corresponding flat
model. The fiducial escape laws use log10(fesc10) = −1.22 and
ALPHA_ESC = −0.5 or +0.5. Each pair measures rising minus falling for
volume and mass in percentage points. The three seeds have been studied
before and constitute a physical transfer benchmark.

The model receives only source, capacity, redshift and box size. The
weights are frozen at the 32³ synthetic training configuration. There is
no refit or teacher input. Seven forecasts share work where applicable.

- `balanced_carryAllExpanded` is the prespecified v4 candidate.
- `carryAllExpanded`, `carry030Expanded` and `eventAllBlend` compare
  activation, truncation and the topology correction.
- `carryAll` and `carry030` have no neural readout.
- `directExpanded` uses only the neural model and the constrained
  projection. It has no converged onset, so the formal onset gate stays
  false. Its individual field metrics remain available.

The independent 8L, 384-direction, 32-dose native solution supplies the
physical reference. The 96-direction solution defines angular stability
with that reference. Its own stable recall is therefore a control.
The uncorrected `stockES` field has no transfer ledger. A zero-reserve
diagnostic exposes its photon imbalance and its onset gate remains false.
At z = 6.4 and 6.5, compare 1, 2, 3, 4, 6 and 8 periods at 96 directions,
plus 1L with 384 directions and 1L with 64 doses at 96 directions. A
verified historical 8L1536 label adds a separate comparison using 384 for
stability. A single available arm contributes only field diagnostics.

The independent synthetic panel has twelve pairs at z = 6.5, three
distinct ICs per group at yields 0.92, 0.9551535 and 0.98 in that order.
Native 16³ uses ICs 7600–7602, native 32³ uses 7610–7612, sparse 32³ uses
7620–7622 and sparse 64³ uses 7630–7632. These arms vary source
concentration. Do not interpret them as a physical escape-fraction slope.
The 16³ group also compares 4L versus 8L, 32 versus 64 doses and
sparse versus native at 384 directions. It probes repeatability, periodic
translations, axis swaps, zero and excess source limits, and the response
to fixed-pattern fluence factors 0.999, 0.99999, 1, 1.00001, 1.001.

## Interpreting results

The output directory is printed by the controller. It ends in
`pc_bridge_validation_L256_v1/<git SHA>`. Open `overview.txt` and
`summary.json` first. Read `complete` for coverage, `candidate_passed`
for the original per-field and paired gates and `all_required_checks_passed`
for those gates plus the six fluence monotonicity and contraction checks.
A formal pass can still miss non-stable islands.

- `fields.csv`, `topology.csv` and `responses.csv` contain the individual
  gates, worst grid, volume and mass responses and sign resolution.
  Use xHI > 0.9, periodic six-neighbour connectivity and strict IoU > 0.5.
  Each field needs at least 95% grid precision and recall, at least 95%
  stable island recovery and zero false islands. The reserve tolerance is
  max(5% of the reference, 1e-7 per H), the ledger tolerance is 1e-9,
  the global mean tolerance is 0.001 and paired errors must be at most
  1 pp. Endpoint and onset checks remain active.
- `power.csv` gives the raw and normalized shell errors for
  B = xHI (1 + delta), the cross-correlation and the original 5% criterion.
  It distinguishes the primary band from all shells. Fully ionized
  endpoints use the existing roundoff check. Undefined ratios are
  excluded from measured error counts.
- `by_redshift.csv`, `history.csv`, `crossings.csv` and `matched_power.csv`
  separate timing shifts from raw spectral differences at fixed neutral
  fractions of 0.9, 0.8, 0.5, 0.3, 0.1, 0.05 and 0.01. Crossing
  comparisons require complete histories and unique downward crossings.
  Linear interpolation in z is diagnostic only.
- `references.csv`, `robustness.csv`, `synthetic_controls.csv` and
  `timing.csv` separate numerical controls, cache readback and inference.
  Per-model times include shared stages. Use all_modes_seconds once per
  arm for end-to-end inference. Reference timings can cover a resumed
  segment. They do not establish a full teacher-to-emulator speedup.
- `results/` contains paired receipts and `predictions/` holds physical
  xHI arrays keyed by model name, with input, weight and output digests.
  Files appear when the corresponding cases have been measured.
