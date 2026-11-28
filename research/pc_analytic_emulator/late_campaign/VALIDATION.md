# Late neutral structures in the 256 cMpc box

## Failure in the original cosmological run

In seed 95417, the 128³ v2 field at z=6.5 has a cell-averaged absolute neutral-fraction error of 0.01309 against the photon-conserving teacher. The mass-weighted neutral fraction is 0.054154 versus 0.051134. In the first Fourier shell of the density-weighted neutral field the v2 power is 0.83860 times the teacher power. At z=6 the teacher is fully ionized and v2 retains a volume-averaged neutral fraction of 0.00006907. These are two different prediction errors. A globally balanced photon ledger allows both a misplaced neutral island and a nonzero neutral inventory at the endpoint.

## Fitted quantities

The model sees native emitted photons, hydrogen capacity, the native ES field and the frozen v2 estimate. Calibration uses paired snapshots at a single grid spacing. Deployment uses the same input fields and model weights for each new seed. There are no teacher calls during prediction.

1. The mass model fits the surviving inventory above the photon-count bound. If the box contains A hydrogen atoms and S emitted photons, the surviving mass fraction is at least max(0,1−S/A). Independent training seeds supply separate labels for a strictly positive neutral mass and for complete ionization. A leave-one-seed-out test rejects endpoint thresholds that prematurely ionize any training holdout. Predicted positive masses are also limited by absorption at the source cells.
2. The spatial model learns where this mass resides. A voxel residual uses the native and v2 fields and periodic density- and source-weighted neighborhoods at 4, 12 and 32 cMpc. The second spatial fit uses individual complex Fourier coefficients of density-weighted neutral hydrogen and cellwise neutral fractions. The two residuals are combined before a constrained redistribution. This restores the predicted mass, retains the local absorption bounds, and permits partially ionized cells at island edges to move. Corrections taper with the v2 neutral mass. A separately fitted, mass-preserving first-shell adjustment covers intermediate stages.
3. For evaluation, the field observable is B = (ρ/ρ̄) xHI. We compare the prediction with the teacher on identical Fourier modes. The phase mask is xHI ≥ 0.5. Its disagreement is the fraction of all cells in the symmetric difference of the two masks. The low-k complex residual is the RMS of the band-limited difference in B divided by the RMS of the fully neutral density field. It retains phase information. The photon ledger is recomputed from the saved ionized field and predicted unabsorbed count.

## Matched 21cmFAST fields at 32³

All eight realizations use a 256 cMpc box at z = 10, 9, 8, 7.5, 7, 6.5 and 6. Training used 28 snapshots from seeds 2321, 2322, 2421 and 2422. Validation used 14 snapshots from 2521 and 2522. The blend was selected on validation. The weights were frozen before the 14-snapshot blind replay on 2821 and 2822. These seed assignments apply to the new residual model. The earlier v2 model was already frozen.

| Blind result | v2 | Candidate |
| --- | ---: | ---: |
| Mean voxel MAE at z=6.5 | 0.00074568 | 0.00067072 |
| Mean phase-disagreement fraction at z=6.5 | 0.00070190 | 0.00062561 |
| Mean neutral-mask intersection over union at z=6.5 | 0.98737 | 0.98870 |
| Mean low-k complex RMS residual at z=6.5 | 0.00106038 | 0.00087828 |
| Worst absolute power error across 88 active low-k shells | 0.68568% | 0.68567% |
| Missed / premature saturations across all 14 snapshots | 0 / 0 | 0 / 0 |

The candidate passed all 14 validation snapshots and all 14 blind snapshots. Each held-out seed separately improved voxel MAE, phase disagreement and the low-k residual at z=6.5. The largest blind photon residual was 1.42 × 10⁻¹⁷. Both models already met the 1% shell criterion at this resolution. On blind seed 2822, the absolute mass-fraction error at z=6.5 increased from 1.91 × 10⁻⁵ to 3.53 × 10⁻⁵ even as the spatial scores improved.

The blind archive used a second native binary. An independent control at seed 2521, z=7.5 reproduced all four native input arrays and all ten teacher arrays byte for byte. All other inference identities matched. Production inference still requires the native binary recorded in the fit. Starting from the raw native snapshots alone, inference also reproduced the cached-baseline predictions exactly for seed 2521 at z=6.5 and 6.

The fitted 32³ weights and paired validation and blind metrics are in [n32_model.json](results/n32_model.json) and [n32_evaluation.json](results/n32_evaluation.json).

## Anisotropic stress test at 128³

The same architecture was trained separately on 20 synthetic realizations/load combinations from five seeds at z=6.5 and evaluated on 16 combinations from four other seeds. The 256 cMpc fields vary along one axis and are constant in the other two. Translation symmetry permits a reduced calculation of the teacher and v2. Direct native-array computations at 32³ gave identical teacher fields and a maximum v2 difference of 6.1 × 10⁻¹³ on the checked controls. Candidate training and prediction used full 128³ grids. The data exercise strongly anisotropic neutral structure with few nonzero modes per shell.

| Stress result | v2 | Candidate |
| --- | ---: | ---: |
| Missed saturated endpoints out of four | 4 | 0 |
| Premature saturations out of twelve partially neutral fields | 0 | 0 |
| Mean voxel MAE on partially neutral fields | 0.05309 | 0.05591 |
| Worst voxel MAE on partially neutral fields | 0.10048 | 0.09279 |
| Populated axial low-k shells exceeding 1% | 82 / 84 | 82 / 84 |

The candidate fixes the synthetic endpoint errors. It misses the 1% spatial-power target on this family and increases mean voxel MAE. The [full stress report](results/n128_planar.json) includes each source load, seed, shell-count summary and the ledger. The [stress driver](planar_stress.py) supports the direct 3D PC solver.

## Decision for the intended application

The original 128³ cosmological run supplied global histories and shell powers. Paired 3D native and teacher fields for that run are required to measure the new model's residual-island overlap and its Fourier phases. The [Gadi campaign](README.md) fits weights at 128³, reserves new validation and blind seeds, and scores the original 95417 field outside training.

On that realization the z=6.5 voxel MAE and complex residual must both decrease, the phase disagreement must stay at or below v2, and all eight active shells below k = π/16 cMpc⁻¹ must meet 1%. At z=6 the predicted neutral field must vanish everywhere. The same frozen fit must also pass the full-redshift validation and blind reports. The reference throughout is the finite-resolution coeval teacher. Its continuum convergence is a separate measurement.
