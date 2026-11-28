# Choosing an emulator for residual neutral hydrogen

The comparison fixes the native emissivity, atom capacity, ES field and the coeval photon-conserving reference for each realization. It fits on training seeds, checks the photon ledger and power in each resolved shell on validation seeds, and chooses the lowest mean late voxel MAE among eligible candidates. Each seed receives equal weight. The normalized complex brightness residual, neutral mask and exact ionization endpoint are scored independently. The blind seeds do not contribute to candidate weights or ranking.

## Spatial models

The search compares a frozen v2 control, the original late neutral model, a mass-only correction, linear Fourier and median-tree ablations, and 17 trainable variants. They include ridge regression, random features, forests, boosted trees, local MLPs, scattering features, learned spectral convolutions, and direction-dependent exposure models. The last group estimates illumination along several directions and at neighboring exposure steps. The winner may combine one model for continuous neutral fraction with another for whether a cell crosses xHI = 0.5. The final projection respects local atom capacities and the predicted neutral inventory. Validation also compares alternative mass estimates and mixtures of continuous fields. The shortlist and exact rank are recorded in each experiment.

## Initial cosmological fit at 32³

Training on four seeds at seven redshifts produced 46 candidates including controls and combinations. Two other seeds selected a two-head MLP using exposure and wavelet filters for the neutral fraction and a wavelet MLP for the island mask. The seven training epochs were z = 10, 9, 8, 7.5, 7, 6.5 and 6. The archived confirmation set contains four realizations withheld from this search. Some of these realizations had been used for evaluation in the history of the frozen v2 backbone.

| Diagnostic on the four archived seeds | v2 | Selected |
| --- | ---: | ---: |
| Mean voxel MAE at z=6.5 | 0.00073264 | 0.00055568 |
| Mean neutral-mask disagreement at z=6.5 | 0.00078583 | 0.00070190 |
| Mean low-k complex residual at z=6.5 | 0.00106367 | 0.00072796 |
| Worst of 160 defined active low-k power errors | 0.626% | 0.626% |

All 28 archived snapshots passed. The largest relative photon residual was 4.44 × 10⁻¹⁷. The largest island's volume error grew from 12.5 to 15.5 cells on average, and the line-of-sight chord CDF error rose from 0.00126 to 0.00233. The search improved voxel locations more consistently than the size distribution. A separate search trained models directly on the native fields without the v2 predictor. A local multiscale MLP reached late MAE 0.01239. Adding directional exposure and cell-opening time reduced it to 0.000661. This direct angular MLP passed all 14 validation snapshots with worst active-shell error 0.525%. On the same cases, v2 reached late MAE 0.000747 and the selected residual model reached 0.000579.

Two newly simulated cosmological seeds, 77151 and 77152, tested this frozen seven-epoch model at 43 redshifts each from 20 to 3. On the dense redshift grid the model reached mean late MAE 0.000812. One of 496 active shells exceeded 1%, reaching 1.228% at z=6.7 in seed 77152. The original v2 and previous late model both passed that two-seed shell test. The seven-epoch winner therefore did not meet the full-redshift criterion.

The measured comparison, morphology results, native-only ablation and independent histories are provided in [L256_N32_search.json](L256_N32_search.json), [N32_archived_morphology.json](N32_archived_morphology.json), [N32_native_input_only.json](N32_native_input_only.json) and [N32_first_full_history.json](N32_first_full_history.json). The [seven-epoch weights](L256_N32_winner.json.gz) decompress to SHA-256 `0ad94b5e35d096e2ee4757a7dc5acb9edb3b358bb887c1283eae590dd536ff97`.

## Spatial stress test at the 128³ cell spacing

A 32³ nonseparable random motif repeated across each axis gives a 128³ field at 2 cMpc spacing with the 256 cMpc transport boundary. On 12 held-out seed/load pairs a separately fitted exposure-wavelet model reduced mean MAE on the six partially neutral fields from 0.001655 to 0.000989. On the three populated low-k shells per partial field, the worst error fell from 7.11% to 3.66%. Seven of 18 populated shells exceeded 1%. Five additional shells per partial field had no power because of the periodic repetition. Both models correctly classified all six saturated fields. [Periodic-motif results](N128_periodic_motif.json)

## Reproducing the 256 cMpc cosmological target

We regenerated the 35 coeval 21cmFAST snapshots of seed 95417 from z = 20 to 3 with the original 384³ initial density mesh and 128³ ionization mesh. Across 2,310 archived shell measurements, every mode count matched. The largest absolute change in native mean neutral fraction was below 6 × 10⁻⁷ and the largest relative difference in a nonzero native shell power was 5.43 × 10⁻⁵. At z = 6.5 the finite photon-conserving solver reproduced the original teacher mass fraction within 1.48 × 10⁻⁸ and all 66 shell powers within 3.48 × 10⁻⁷ in relative units. It also returned exactly zero neutral hydrogen across the full z = 6 box. These checks establish which reference field the emulator is being fitted to. The degree of convergence under further spatial, angular or dose refinement is a separate physical question. [Native replay](N128_native_replay.json) · [PC reference replay](N128_PC_reference.json)

[Run the independent Gadi selection campaign](../README.md)
