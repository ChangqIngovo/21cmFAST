# Target-resolution reduced-dose emulator

This release fits a voxel-space correction for 256 cMpc, 128³ ionization grids with 384³ native density grids. At a partially ionized late epoch it evaluates the finite 96-direction transport with 8 and 16 doses, learns the correction to the 32-dose reference and conserves independently extrapolated escaped and retained photons. The network takes 41 features and uses two tanh layers with 64 and 32 units. Independent realizations supply the high-fidelity training labels.

## Run on a complete coeval history

Start in a checkout of the `late-neutral-emulator` branch with the original 21cmFAST campaign's Python, SciPy, NumPy, and C++17/OpenMP environment active. Set `PC_PYTHON` to its Python executable if needed. Each input is the `epoch_index.json` produced by the original 35-snapshot L256/N128 coeval series. Calibration uses the z=6.5 coeval from each training index. The reserved seed 95417 is excluded from calibration.

```bash
export PC_REPO="$(git rev-parse --show-toplevel)"
export PC_PYTHON="$(command -v python3)"
export PC_INDEX="/path/to/held-out/epoch_index.json"
export PC_OUTPUT="/path/to/results/held-out"
export PC_MODEL="/path/to/results/models/eight-sixteen.json"
export PC_TRAIN_INDICES="/path/to/train-indices.txt"
qsub -P "$PROJECT" -l "storage=gdata/$PROJECT+scratch/$PROJECT" -v PC_REPO,PC_INDEX,PC_OUTPUT,PC_MODEL,PC_TRAIN_INDICES,PC_PYTHON "$PC_REPO/research/pc_analytic_emulator/multifidelity/run_fidelity32.pbs"
```

The training-indices file contains one index path per line with at least two distinct calibration seeds, separate from the evaluation seed. The script fits once if the numeric model file does not already exist. This release includes the fitted-model builder. To reproduce the study's training split, supply seeds 77011 and 77012 with matching native settings and the finite 96-direction, 32-dose references.

The output directory contains one `z*/fields.npz` and a signed-input and photon-budget receipt `z*/report.json` per snapshot. `history.csv` gives the neutral mass fraction and volume fraction, numbers of surviving cells, runtime, and method for z=20 to 3 at increments of 0.5. `comparison.csv` gives the voxel MAE and neutral-region IoU for native ES, finite PC, and the emulator. `spectra.csv` contains mode counts, powers and signed errors for 66 shells of the density-weighted brightness proxy B=xHI × ρ/mean(ρ). For a zero reference spectrum, the absolute powers remain available and the ratio is empty.

The driver uses archived frozen V2 for z>6.5. At lower redshift it uses the reduced-dose network. Source-rich states with native mass-weighted neutral fraction at or below 0.02536870445869864, and every otherwise predicted all-zero field, are verified with the full 96-direction/32-dose calculation. This explicitly charged terminal fallback preserves rare surviving cells; the full-solver count and wall time are written separately. The stored 32-dose labels are used only by calibration and after-the-fact assessment. The finite reference itself has no certified spatial or angular convergence.

[中文技术结果、误差分解与文献对照](TECHNICAL_SUMMARY_ZH.md)

## Development measurements

At z=6.5, two independent 128³ validation boxes gave voxel MAEs of 0.001556 and 0.001572 for the 8/16-dose network, versus 0.009474 and 0.014047 for frozen V2. All 132 measured power-spectrum shells fell within 1% of the finite references; the maximum error per box was 0.873% and 0.738%. A separate B16 learned optical-clock model reduced the two MAEs to 0.001494 and 0.001491 but reached 1.175% and 1.099% at high k.

The preceding 4/8-dose experiment gave 0.003288 voxel MAE and 66/66 shells within 1% in a separate blind realization at z=6.5. Its approximate terminal classifier set 37 surviving cells to zero at z=6, motivating the finite terminal check in this driver. For seed 95417 that earlier model passed 1,847/1,848 nonzero shells over 35 snapshots. Its largest deviation, −1.363%, was in the lowest shell at z=6.5. These whole-history and blind numbers belong specifically to the earlier 4/8-dose experiment. Independent reserve performance, end-to-end Gadi runtime and full-history metrics for this retrainable 8/16 driver remain to be established.
