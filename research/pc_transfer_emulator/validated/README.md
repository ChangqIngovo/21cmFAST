# Resolution-matched coeval transfer test

This experiment uses genuine 21cmFAST density, emissivity and ES neutral-fraction fields on a 32³ ionization grid in a 64 cMpc box, with 96³ initial conditions. Each grid cell is 2 cMpc wide, matching the 256 cMpc, 128³ target. The 64 cMpc box omits long-wavelength modes present in the target volume.

The PC teacher uses 96 angular directions, 32 exposure batches, finite opacity and a source-centred periodic tracing cube. The frozen emulator uses the native photon source and absorber capacity, a 16-update opening-time initializer, and 32 ordered angular exposure layers. Its three fitted spatial coefficients model optical-depth and neighbour corrections to a continuous fraction. Three separate fitted mass coefficients estimate the neutral inventory. Projection enforces that inventory, the unit interval and the local upper bound. The source-limited branch uses a positivity and optical-depth check. It needs no fitted normalization. Inference reads two fields plus redshift.

Fit seed 34791 at seven redshifts, listed in `run.py`. Development seed 34792 and prospectively reserved seed 34793 each have 48 coeval outputs from redshift 20 to 3. The frozen head remained fixed for both evaluations. Alternative local residual regressions increased development MAE. Extending the encoder to 64 layers returned the same fields at the checked redshifts 6.0 and 6.25. Seed 34793 was excluded from these decisions.

Cells are counted with strict `xHI > 0.9`. Test precision and recall separately at 95%, and require empty predicted masks when the teacher mask is empty. The physical low-k cut is `k < π/16 cMpc⁻¹`, covering two populated shells in this box. A separate diagnostic compares the eight lowest shells up to `k < 8 × 2π/L`, or `π/4 cMpc⁻¹` for this experiment. Both use the same paired Fourier modes and record raw and neutral-mass-normalized errors. Saturated teacher fields have undefined fractional spectra. The signed photon residual uses the predicted independent reserve, total native photons and absorbed hydrogen-equivalent inventory.

## Reproduce

Run from the repository root in the standard 21cmFAST environment with a C++17/OpenMP compiler. The preparation step regenerates the stock 21cmFAST coevals and the original teacher. Independent compatible C implementations supplied the local reference data. The stock reference and sparse evaluation agreed to within `3.2e-15` per cell on three canonical L64 controls. The trained model and its application have independent entry points.

```bash
module=research.pc_transfer_emulator.validated.run
data=pc_transfer_l64
for seed in 34791 34792 34793; do
    python3 -m "$module" prepare --data "$data" --seed "$seed" --threads 32
done
python3 -m "$module" fit --data "$data" --output "$data/model.json" --threads 32
for seed in 34792 34793; do
    python3 -m "$module" evaluate --data "$data" --seed "$seed" \
        --model "$data/model.json" --output "$data/rows_$seed.json" --threads 32
done
```

Apply the distributed frozen model to a native snapshot without a teacher array.

```bash
python3 -m research.pc_transfer_emulator.validated.run predict \
    --native pc_transfer_l64/native_34793/z6.25.npz --z 6.25 \
    --output pc_transfer_l64/predicted_z6.25.npz --threads 32
```
