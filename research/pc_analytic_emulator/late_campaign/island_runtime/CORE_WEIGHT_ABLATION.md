# Input width and training-cell weights over a reionization history

This experiment asks whether a smaller set of spatial features can recover highly neutral cells consistently across redshift. All eight output channels retain the established targets. For cells with teacher xHI > 0.9, we multiply the sample's contribution to the existing loss by 0.5, 1, 2 or 4. The same factor applies to every output channel. The training code renormalizes the weights within each snapshot and balances snapshots within training seeds. The factor 1 retains the original six-stratum sampling weights, which already give rare highly neutral cells a larger contribution than uniform cell sampling.

## Input and validation design

The original ranker has 32 inputs, 48 and 32 hidden units, eight outputs and 3,416 parameters. The compact ranker uses eight of those same features and has 2,264 parameters. The selected inputs are native ES xHI, frozen-v2 xHI, Wavelet xHI, local maximum allowed xHI, log density, log(1 + source photons per atom), log global v2 mass-weighted xHI, and the density-weighted Wavelet field smoothed over 4 cMpc. The Wavelet and v2 parents are needed to compute these features. Parameter counts apply to the downstream ranker.

Eight MLP variants share their sampled training cells, fixed physical projection and neutral-mass target. A ninth variant, `profile_only`, applies the same fitted distribution of neutral mass and local bounds and uses the Wavelet ranking. This control needs no additional ranking MLP. Wavelet and the original late Ordinal serve as historical controls. The all-epoch fit learns its profiles and reliance on the Wavelet anchor from all eligible positive training snapshots. At exact parent saturation the prediction remains zero. Outside the late mass-calibration regime, the parent mass and reserve are retained. Individual fields may be unchanged at epochs where training already supported the parent.

The development selection counts failures across every observed epoch. With several eligible candidates, smaller worst-epoch field MAE takes precedence over mean MAE. In partially neutral fields, the target for each of the eight low-k shells is a maximum of 1% error in the raw and mean-normalized brightness power. The brightness field is (density / mean density) × xHI. The all-epoch highly neutral grid-cell thresholds are precision and recall of at least 90% when such cells exist. When the teacher contains none, predicted counts must also be zero. The endpoint and photon ledger checks apply throughout. A candidate is confirmed only if it passed development and then both reserved complete histories under the same criteria.

## Reproduce the paired 32³ control

The program can fit either archived seed and evaluate its partner across fourteen snapshots. Seven use archived coeval inputs, and the seven intermediate epochs interpolate native inputs and recompute the finite teacher. The original and reversed runs each fit their own Wavelet parent. The weights 1, 2 and 4 form the original grid. The 0.5 factor is an exploratory follow-up in this small study. The L256 high-resolution design fixes all four factors before evaluating any model on the two reserved histories. The JSON report is written to the output path you specify and contains per-epoch field, core, power and ledger measurements.

To reproduce the forward control from the checkout in the prepared physics environment, with the series adapter on PYTHONPATH:

```bash
OPENBLAS_NUM_THREADS=1 python3 -m research.pc_analytic_emulator.late_campaign.island_runtime.check_core_weights \
  --controls "$PC_LATE_PARENT/bundle/controls" --v2-release "$PC_LATE_V2" \
  --threads 2 --scope all_epochs --output forward_n32.json
```

Add `--reverse-seeds` and change the output to reproduce the reversed control. Use `--scope late` to reproduce the original nine-epoch forward comparison.

## Run the 128³ comparison on Gadi

```bash
git switch late-neutral-emulator
git pull --ff-only origin late-neutral-emulator
bash research/pc_analytic_emulator/late_campaign/submit_core_weights.sh
```

The box is 256 cMpc and the initial density grid is 384³. The launcher reuses the paired field archives from the previous island campaign. When this campaign is still incomplete, it can submit or resume the pinned precursor run. It uses the existing verified late-field archive as input. Three 32-core history jobs each reuse ten matched epochs and generate the remaining 36, for 46 true coeval training snapshots per seed (77011, 77012, 77013). Each history goes from z = 20 to 3. An analysis job then fits the heads, replays the known validation histories (77021, 95417), freezes the candidate choice and evaluates all 46 epochs of seeds 88231 and 88232. These last two seeds are disjoint from fitting and selection and are reused from the previous island campaign.

The default output directory is `/g/data/qp00/sz4640/21cmfast_runs/core_weights_L256_N128_v1`. The optional `PC_CORE_ROOT` selects another destination. The release and archive path overrides follow the preceding island campaign. Re-running the launcher reuses matching completed work. Per-seed CSV and JSON files are in `reports/`, and `models/selection.json` records the development choice before scoring the reserved histories. Read the final result with:

```bash
out=/g/data/qp00/sz4640/21cmfast_runs/core_weights_L256_N128_v1
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["confirmed_all_epoch_model"])' "$out/reports/summary.json"
```

A null selection records that no model qualified. Per-epoch failures and the raw measurements are retained for each candidate.
