# SCRIPT and C²-Ray on the L256 escape-fraction slope inputs

The inputs are cumulative escaped source photons and hydrogen capacity in units of the mean H count per native cell. The fourteen fields cover the two slopes at fixed yield and matched total photon count for three seeds at redshift 7.5, plus the matched pair for seed 107031 at redshift 6.5. The observable is 100 times the volume-averaged neutral fraction for the rising slope (+0.5) minus that for the falling slope (−0.5), in percentage points.

## Reproduce a paired run

From the repository root, unpack the supplied input archive into a working directory. The archive contains a manifest with the SHA-256 of each original array. The optional native replay CLI can also regenerate the fields.

```bash
unzip L256_matched_inputs.zip -d fields
git clone https://github.com/cosmic-reionization/pyC2Ray.git pyC2Ray-pinned
git -C pyC2Ray-pinned checkout --detach 5befb722128c638ce94026bab0cd95fb797b0ee7
export PC_C2RAY_SOURCE="$PWD/pyC2Ray-pinned"
export FC=gfortran SCRIPT_FC=gfortran
module_name=research.pc_transfer_emulator.photon_accounting.external_snapshot
case_dir=fields/seed107031/z6.5
for slope in falling rising; do
    for method in script c2ray; do
        python -m "$module_name" "$method" "$case_dir/matched_${slope}.npy" \
            "results/N16/${method}_${slope}" --grid 16 --redshift 6.5 \
            --capacity "$case_dir/capacity.npy" --steps 16 --precondition --tile-sources
    done
done
```

Each result directory contains a neutral fraction map and a JSON receipt with the native/solver input hashes, budgets, volume and mass means, and solver diagnostics. Pass a fresh output directory for every run. For SCRIPT at science resolution use `--grid 128`. The pyC2Ray CPU driver traces one source at a time. Every native case contains roughly two million radiating grid cells. Increasing the C²-Ray grid beyond the measured range requires a separate runtime estimate.

## Physical and numerical conventions

- The paired solvers receive the same source and capacity. For a coarser grid, both inputs are block-averaged and physical counts use the larger cell volume. Each radiating target cell is represented at its centre. Both solvers use every positive source at its supplied normalization.
- SCRIPT uses the original periodic photon redistribution kernel, byte-identical to reion-script 1.0.5. Outside full saturation its ionized hydrogen mass must account for the total photon supply. Above saturation the global excess is recorded as surplus.
- C²-Ray uses the pinned upstream Fortran short-characteristics, monochromatic photoionization and hydrogen chemistry kernels. Each coeval exposure starts from neutral hydrogen, uses constant source rates and a fixed density, and disables recombination, collisions, helium and thermal evolution. The total emitted by each source is its cumulative input. The effective cross section is 2.7173135802469135e-18 cm² and the mean comoving H density is 2.06445302513783e-7 cm⁻³. The driver traces within one source-centred periodic cube, with a native subbox stopping threshold of 1e-10. Its surface counter combines finite-domain outflow and subbox truncation. The reported residual compares the sum of field ions and the surface counter with the emitted total. The chemistry iteration tests changes in ionization fractions.
- `--steps` controls C²-Ray exposure refinement. `--precondition` changes the iteration guesses. The unchanged ray and chemistry kernels determine whether a step meets the requested tolerance. The optional `--tile-sources` evaluates the same upstream kernels in small source-centred tiles where the native stopping criterion permits it. Brighter or optically exposed sources fall back to the full domain. These controls apply to C²-Ray. Set `--source-threads 4` (or the allocated number up to 32) to enable OpenMP source summation. The default uses one worker. Match the requested workers to the CPU allocation. Each slope measurement applies to its stated spatial resolution.

## Native-grid timing sample

On the seed 107031 matched rising input at redshift 6.5, all 2,097,152 cells radiate. A uniform sample of 192 distinct source cells took 0.184 CPU seconds for a single radiation sweep with initially neutral gas. With the archived late finite-PC opacity held fixed, 167 of the same 192 sources required full-domain traces and the sweep took 62.98 CPU seconds. The sample used the actual native source positions and luminosities. It provides a cost diagnostic at two optical states. Full native-grid C²-Ray slopes require full exposures for both source models.

The paired slope summaries and measured seed ranges are in [external_solver_slopes.json](verification/external_solver_slopes.json).
