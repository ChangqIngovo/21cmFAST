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

## Dense redshift fit and remaining neutral islands

The dense development set contains four training and two validation seeds, each sampled at 43 redshifts from 20 to 3 with spacing 0.1 across the final transition. On seed 2521 at z = 6.1 the finite teacher retains one voxel above xHI = 0.5. Its mass-weighted mean is only 2.23 × 10⁻⁵. All 43 initial dense candidates missed this neutral phase. A second supervised head estimates the small remaining field from the signed local photon-dose margin, the surrounding gas and adjacent dose bins. Its fit used the four training seeds. Of 360 predetermined combinations evaluated on validation, 108 passed the shell, photon, phase and endpoint checks.

The first dense finalist was frozen before generating the teacher labels for seeds 77251 and 77252. Across their 86 snapshots it passed all 496 active low-k shells and all 16 additional shells in the transition regime. The worst active error was 0.556%. The mean late voxel MAE decreased from 0.0008725 to 0.0005076, neutral-mask disagreement from 0.0009623 to 0.0006902, and complex low-k RMS from 0.001852 to 0.000720. Both missed and false saturation counts were zero on these independent histories. On one known *training* snapshot the finalist retained a small false neutral residual. The code also supports a stricter cutoff fitted against every training endpoint. These measurements pertain to the 32³ grid. [Dense results and weights](full-results/dense-tail/RESULTS.md) · [Training and inference](../../tail_model/README.md)

## Comparing late-stage candidates on the 128³ cosmological fields

The two full training fields at z = 6.5 were generated from seeds 77011 and 77012. The table gives the independent validation measurement on seed 77021, using the same native source field, atom capacities, finite teacher, and Fourier modes. Phase disagreement is the fraction of cells with a different classification at xHI = 0.5. The shell column is the largest absolute fractional power error in the eight nonzero bins below π/16 cMpc⁻¹.

| Model | Voxel MAE | Phase disagreement | Low-k complex RMS | Worst shell |
| --- | ---: | ---: | ---: | ---: |
| Frozen v2 | 0.0094740 | 0.0080867 | 0.0102302 | 8.7240% |
| Two-seed wavelet MLP with a learned neutral inventory | 0.0042493 | 0.0044527 | 0.0043354 | 1.4827% |
| Two-seed scattering MLP with a learned neutral inventory | 0.0045880 | 0.0049362 | 0.0045676 | 1.1374% |

Each two-seed candidate exceeded 1% in shell 2 only. The wavelet model produced the lowest voxel error in this comparison. The prototype with a separate shell-response calibration reached 1.0084% on the same validation field. Its upstream spatial fit used 77011 and its spectral calibration used 77012. Repeated candidate selection on 77021 makes these validation measurements. A final frozen 128³ candidate still needs an all-redshift test including the z = 6 saturation check on 95417 and independent realizations.

For the middle of reionization, a stage-dependent adjustment was fitted to the eight brightness shell amplitudes on 77011 and 77012 at z = 7.5, 8, 8.5, and 9. It preserves the inferred neutral mass and neutral-phase classification while redistributing neutral hydrogen within the local capacity bounds. On 77021 and 77022 the largest error over the 64 shells decreased from 1.021% to 0.203%. This measures the four tested epochs. The redshift-dependent calibration and the high-resolution experimental weights in this section are development results. The checked-in campaign provides the training and blind-evaluation entry points.

## Spatial stress test at the 128³ cell spacing

A 32³ nonseparable random motif repeated across each axis gives a 128³ field at 2 cMpc spacing with the 256 cMpc transport boundary. On 12 held-out seed/load pairs a separately fitted exposure-wavelet model reduced mean MAE on the six partially neutral fields from 0.001655 to 0.000989. On the three populated low-k shells per partial field, the worst error fell from 7.11% to 3.66%. Seven of 18 populated shells exceeded 1%. Five additional shells per partial field had no power because of the periodic repetition. Both models correctly classified all six saturated fields. [Periodic-motif results](N128_periodic_motif.json)

## Reproducing the 256 cMpc cosmological target

We regenerated the 35 coeval 21cmFAST snapshots of seed 95417 from z = 20 to 3 with the original 384³ initial density mesh and 128³ ionization mesh. Across 2,310 archived shell measurements, every mode count matched. The largest absolute change in native mean neutral fraction was below 6 × 10⁻⁷ and the largest relative difference in a nonzero native shell power was 5.43 × 10⁻⁵. At z = 6.5 the finite photon-conserving solver reproduced the original teacher mass fraction within 1.48 × 10⁻⁸ and all 66 shell powers within 3.48 × 10⁻⁷ in relative units. It also returned exactly zero neutral hydrogen across the full z = 6 box. These checks establish which reference field the emulator is being fitted to. The degree of convergence under further spatial, angular or dose refinement is a separate physical question. [Native replay](N128_native_replay.json) · [PC reference replay](N128_PC_reference.json)

The original late failure was reproduced on the 128³ fields. At z = 6.5 the frozen v2 MAE was 0.01308662, against the published 0.01308651. Its neutral-mask IoU was 0.86764. All eight active low-k shells exceeded 1%; the first shell had −16.140% power error despite a cross-correlation of 0.99828. The 29 regenerated references from z = 20 to 6 agree with every available archived shell at a maximum relative difference of 3.48 × 10⁻⁷. The six later archived volume means are exactly zero, which uniquely specifies each nonnegative teacher field. [Original v2 residuals](N128_original_v2_z6p5.json) · [Teacher across redshift](N128_teacher_history.json)

Refining the finite reference also changes neutral morphology. At z = 6.5, increasing the angle count from 96 to 384 at fixed 32 doses changed the voxel MAE by 0.0140 and 0.0152 between the two reference solutions on 64 cMpc subvolumes of seeds 95417 and 78157, respectively. Keeping 96 angles and doubling the doses changed the fields by 0.00118 and 0.00105. These crops retain the target grid's 2 cMpc cells but shorten the periodic travel boundary. Emulation accuracy against the specified 96-angle teacher and convergence of the underlying transport therefore require different measurements. [Finite-solver sensitivity](finite_PC_sensitivity.json)

## Scale dependence at fixed stage of reionization

For seed 95417 we interpolated each method's archived shell powers to its own crossing of the chosen mass-weighted neutral fraction. On the upper half of the Nyquist band, 0.785–1.571 cMpc⁻¹, the PC/native ES ratio of mode-weighted dimensionless brightness power was 0.930, 0.802, 0.634, 0.407 and 0.274 at neutral fractions 0.90, 0.75, 0.50, 0.25 and 0.10. All 33 shells had less PC power at half ionization. At the same stage the low-k ratio was 1.029 for k < 0.196 cMpc⁻¹. The suppression in this box therefore persists after matching the global stage. The statistic uses the proxy B = xHI ρ/⟨ρ⟩ and the same Fourier modes in both fields. The final grid band is sensitive to ionization-grid resolution. [Matched-stage measurements](N128_matched_xHI_power.json)

The photon ledger constrains total absorbed photons. The power spectrum also depends on where they were absorbed. Choudhury & Paranjape traced resolution-dependent large-scale HI bias to the balance of ionized bubbles and partially ionized cells. Park et al. calibrated the reionization history of an excursion-set model through a redshift adjustment. These comparisons involve different spatial prescriptions, so the measured high-k ratio applies to the finite solver and ES implementation compared here. [Choudhury & Paranjape 2018](https://arxiv.org/abs/1807.00836) · [Park et al. 2022](https://arxiv.org/abs/2112.05184)

[Run the independent Gadi selection campaign](../README.md)
