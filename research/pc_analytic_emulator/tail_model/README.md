# Late neutral survival

The field model routes snapshots with a very small v2 neutral mass and a photon-to-atom ratio in [1, 1.6) to a trained terminal head. It uses signed pre-clipping local exposure margins, neighboring dose-bin responses and a finite set of fixed angular exposure layers. A bounded continuous neutral field supplies a predicted absorbed and unabsorbed inventory. A second calibrated model optionally estimates the largest surviving neutral fraction using a monotone fit to training snapshots. Both models take only native fields and the frozen v2 baseline at inference.

## Existing frozen N32 model

The model and its evaluation records are under `late_campaign/model_search/full-results/dense-tail/`. Run the following from the repository root, with the local native and matching frozen v2 outputs from a single snapshot. The frozen transfer module must be importable for `--v2-release`. To use an existing v2 prediction instead, supply `--baseline /path/to/fields.npz`.

```bash
A=research/pc_analytic_emulator/late_campaign/model_search/full-results/dense-tail
mkdir -p "$RUN_ROOT/models"
gzip -dc "$A/winner.json.gz" > "$RUN_ROOT/models/dense-tail.json"
python3 -m research.pc_analytic_emulator.tail_model.runtime predict \
  --model "$RUN_ROOT/models/dense-tail.json" --native "$NATIVE_DIR/source.npz" \
  --baseline "$V2_DIR/fields.npz" --redshift "$Z" --output "$RUN_ROOT/prediction"
```

The output directory contains `fields.npz` (source, capacity, native and surrogate fields and budgets) and `report.json` (model digest, native seed, redshift and independently recomputed photon ledger). Use a new output directory per snapshot. The checks enforce native/physics fingerprints, baseline assets, resolution and the numerical implementations recorded in the fit. An N128 campaign fits its own models with its own matched native build. The N32 weights are tied to the recorded N32 native library digest.

## Fit on a campaign manifest

The manifest supplies seed-disjoint `train`, `validation` and `blind` splits, coeval native fields, v2 predictions and photon-conserving teacher fields. Training needs both partially neutral and fully ionized histories near the endpoint. First run the existing spatial search with the incumbent fitted on this manifest. Its fitted spatial components and completed selection report enter the terminal search even if the first selection returned scientific status 2 for zero eligible candidates.

```bash
python3 -m research.pc_analytic_emulator.tail_model.search \
  --manifest "$MANIFEST" --incumbent "$INCUMBENT" \
  --previous-search "$SPATIAL_SEARCH" --output "$RUN_ROOT/terminal"

python3 -m research.pc_analytic_emulator.tail_model.runtime evaluate \
  --model "$RUN_ROOT/terminal/winner.json" --manifest "$MANIFEST" \
  --split blind --output "$RUN_ROOT/terminal/blind.json"
```

The selector fits three terminal bases on training seeds. It combines up to four fitted spatial-inventory models with three routing limits, five gains and two peak-calibration options. It checks coverage, boundedness, photon conservation, exact endpoints, every supported active shell, partially neutral transition shells and per-seed late structure on validation. Among the eligible configurations it minimizes equal-seed late field MAE, with the frozen mask, Fourier and shell tie-breakers. Exit status 2 records a scientific failure. `protocol.json`, `fitted.json`, `selection.json`, `validation.json` and `winner.json` record the resulting lineage and model. The fit excludes the prospective split.

## Require known training endpoints before a separate prospective test

A second selection can require exact global saturation and presence of any cell with `xHI >= 0.5` on every known training snapshot. It filters the original validation-eligible configurations and uses their original validation rank. The new scoring manifest must reproduce the same training/validation snapshots by digest and reserve new blind seeds. Freeze it before making any new teacher fields.

```bash
python3 -m research.pc_analytic_emulator.tail_model.qualify \
  --manifest "$MANIFEST" --incumbent "$INCUMBENT" --spatial-search "$SPATIAL_SEARCH" \
  --tail-search "$RUN_ROOT/terminal" --score-manifest "$NEW_MANIFEST" \
  --output "$RUN_ROOT/terminal-qualified"

python3 -m research.pc_analytic_emulator.tail_model.runtime evaluate \
  --model "$RUN_ROOT/terminal-qualified/winner.json" --manifest "$NEW_MANIFEST" \
  --split blind --output "$RUN_ROOT/terminal-qualified/blind.json"
```

On Gadi, the bundled PBS job requests 32 CPUs and 128 GB. Export the parameters used above and submit the corresponding action. `REPOSITORY` is the checkout containing `research/` and `PYTHON` is the absolute interpreter of the working campaign environment. `SPATIAL_SEARCH` includes the fitted component files even when the spatial eligibility stage found no winner.

```bash
JOB=research/pc_analytic_emulator/tail_model/run.pbs
qsub -v ACTION=fit,REPOSITORY,PYTHON,MANIFEST,INCUMBENT,SPATIAL_SEARCH,RUN_ROOT "$JOB"
qsub -v ACTION=qualify,REPOSITORY,PYTHON,MANIFEST,INCUMBENT,SPATIAL_SEARCH,RUN_ROOT,NEW_MANIFEST "$JOB"
qsub -v ACTION=blind,REPOSITORY,PYTHON,MANIFEST,RUN_ROOT,NEW_MANIFEST,MODEL,SCORE "$JOB"
```

Submit a dependent stage after the preceding `selection.json` has `suitable: true`.
