# L256 search for neutral islands and spectral accuracy

Run the controller from the pinned checkout in a persistent Gadi terminal.

~~~bash
PC_EXPOSURE_AUDIT=1 bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh competition-search
~~~

The same command resumes an interrupted controller at the same revision.
The normal competition remains separate. A second terminal can inspect progress.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh competition-search-status
~~~

The default output directory is

~~~
/g/data/qp00/$USER/21cmfast_runs/pc_distilled_emulator_L256/<revision>/competition-search/
~~~

* **search.json** records the design, all internal scores and the selected recipe.
  For each whole-field variant, folds contains both arms of each withheld seed.
  Its totals report mean MAE, counts of fields passing the volume, grid and power
  checks, and pooled island and grid errors. The smallest island has one cell.
* **adopted.json** binds the selected checkpoint and both frozen controls.
  **competition.json** holds the fitted emulator or the unchanged response
  model with the rejection decision attached.
* **summary.json** records one of two outcomes. A winner proceeds to 206
  fields including the original focus regions, both escape-fraction slopes
  and histories from redshift 20 to 3. Check **full_release_passed** separately
  from completion. If no recipe passes, the signed summary records
  `selection_rejected=true`, `validation_skipped=true`, `completed=0`,
  `complete=false` and `full_release_passed=false`. The selection reason
  appears under `competition_report`. The controller then finishes normally.
  Repeating the launch preserves this decision. Retry applies only to a
  stopped controller after an operational failure.

## Training and selection

The fit uses only the registered 256 cMpc training trajectories on a
128³ grid with 1536 directions, eight box lengths and cumulative exposures
8, 16, 24 and 32. Three initial density fields have two slope prescriptions
each at redshift 6.5. Each graph fit withholds both arms and every exposure
of one initial condition. The shared response backbone has already seen
these seeds. Only the subsequent campaign evaluates generalization.

The Cartesian product has 96 recipes. Each starts from a fresh graph with
initialization seed 6840, eight features per face, a 24-unit SiLU readout,
Adam and an 8³ training core with a complete periodic message halo.

| Factor | Values |
| --- | --- |
| Message rule | Pooled, straight, axial |
| Depth and hidden width | 3 × 24, 4 × 32 |
| Loss vector | Default, neutral, sharp, island |
| Initial rate, decay, full updates | 0.0025 cosine 3000, 0.0018 linear 4800 |
| Copies of each terminal exposure per epoch | 1, 3 |

| Loss | Smooth MAE scale | CE | Extra weight near 0.9 | Volume | Soft mask | Topology |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0.009 | 0.15 | 1.5 | 0.30 | 0 | 0 |
| Neutral | 0.009 | 0.15 | 4.0 | 0.45 | 0.22 | 0 |
| Sharp | 0.003 | 0.08 | 1.5 | 0.20 | 0.07 | 0 |
| Island | 0.009 | 0.15 | 1.5 | 0.30 | 0.10 | 0.09 |

The topology loss targets isolated neutral cells and pairs of adjacent
neutral cells. It weights positive singletons by 2.4. Only centres with
six observed neighbours and real internal faces contribute. No crop edge
is joined to an unrelated opposite edge. The mass constraint is differentiated
through the shared logit shift. Fourier diagnostics use the whole box.

Each recipe first receives 256 updates in each fold. A fixed sample of
24 matching 10³ cores per withheld arm measures relative changes in MAE
and strong-grid disagreement, equally weighted. The local projection
uses the predicted mass. This screen compares 288 fits. The prior three
recipes and two additional challengers per message rule then restart at
full training length. The 27 fits produce 36 whole-box configurations
by varying the correction gain between 0.75 and 1 and switching boundary
protection on or off. Each configuration is evaluated on all six terminal
fields. This is a finite search with early elimination.

Promotion requires fewer misclassified strong grids and lower aggregate
MAE, with at most 5% higher MAE in any individual field. Missed or false
islands cannot increase in aggregate. The number of passing fields cannot
fall for the grid, volume, primary or all-shell power tests. Whole-box
selection uses all fine-reference islands, threshold 0.9 and strict
IoU above one half. It ranks passing configurations by missed islands,
false islands, wrong grids, primary passes, all-shell passes, volume passes
and MAE, in order. The winner is refitted once on all training seeds.
The independent run uses the full ordered decoder and the established
384/1536 stable-island and 5% raw and normalized spectral tests.
The inventory stays fixed throughout this comparison.

## Single-dose spatial experiment

Set `PC_EXPOSURE_AUDIT=1` on the first launch to include this experiment.
The controller remembers the choice on resume. Without this option the
controller runs just the graph search. Once adoption finishes, one extra
PBS job (32 CPUs, 128 GB, 24 h maximum) compares the spatial feature design
from [the small-volume study](ISLAND_SEARCH.md) on the six training fields.
It runs even if the graph search rejects every candidate. Results have no
effect on the independent graph campaign.

The job uses the frozen L256 response model for its mass and baseline field.
An OpenMP kernel computes only the moments needed at the nominal exposure
for each field. The 1536 directions, 18 threshold updates and 76-offset
limit match the pilot encoder. The limit describes the feature stencil.
The teacher path is eight box lengths. The stencil has a much smaller
relative reach in a 256 cMpc box, which the experiment needs to test.

All 13 recipes in `island_exposure_training.RECIPES` share these features.
Each NumPy fit uses up to 200,000 uniformly sampled cells per training
field and withholds both arms of one seed. The readout is scored on all
cells in each withheld box. The remaining backbone saw the training seeds.
The metrics compare the two single-dose proposals before ordering, using
the fine reference alone for islands. Neither the 384-direction stability
test nor an independent history test is part of this comparison.

* `exposure_transfer.json` records all 39 fits by recipe and withheld seed,
  the pass counts per field, timings and any skipped endpoints. The signed
  receipt exposes the necessary lower bound on the larger of the two power
  errors when both mean signals are positive. Training skips the comparison
  if any nominal input is outside the registered energy or mass range.
* Eligible heads reduce mean MAE without increasing aggregate wrong cells,
  missed islands or false islands. The numbers of passing grid, volume,
  primary and all-shell tests must hold or improve. The ranking follows the
  graph priorities above. An eligible winner is refitted on all six fields
  and saved as `exposure_readout.json` with its response checksum.
* For a separate research prediction in a compute allocation use
  `island_exposure_gadi.predict(output, source, capacity, redshift=6.5, box_len=256.0, periods=8, threads=32)`.
  Inputs are the search directory and native emitted and hydrogen counts.
  This returns the single-dose xHI cube and unabsorbed photons per hydrogen.
  The saved readout stays outside the 206-field graph assessment.
  A training win cannot establish ordered-dose continuity or transfer.

## Scheduling and recovery

Training, field computations and aggregation run in PBS. The controller
checks receipts, probes one worker per new family and allows at most 32
outstanding jobs. It requests disabled job mail, issues no deletions and
submits ready tasks without dependency chains. With all labels and controls
in place the 96 recipes use a single adoption job. At most three folds run
concurrently with serial BLAS inside the 8 CPU, 64 GB, 24 h allocation.
The upper bound is 191,928 optimizer updates including the single refit.
A completed fold is saved atomically and checked against the input,
recipe, withheld seed and training length on restart.

Only training inputs are acquired before selection. A rejection skips the
validation references, all 206 field jobs and the aggregation job. If a
recipe passes, the 206 field jobs request 8 CPUs, 48 GB and 24 h each. The report requests 1 CPU,
8 GB and 1 h. These are requested limits. Actual usage depends on the
available checkpoints and hardware.

The controller can reuse authenticated geometry and response controls,
including those from competition revision dbca776. A fresh fit checks
the original a933040 spatial/train archive for compatible seed paths,
trajectory receipts and the CNN. Missing producers run as extra PBS work.
If inputs have moved, set PC_DISTILLED_ROOT to the original campaign root
and PC_DISTILLED_RUNTIME to the directory containing runtime.env. A missing
companion to an existing signed receipt must be restored at its recorded
path. Inspect the reported worker log if the controller stops. After fixing
the cause, use the following command for a stopped campaign.

~~~bash
bash research/pc_transfer_emulator/photon_accounting/run_distilled_gadi.sh competition-search-retry
~~~
