# Native photon field corrections

Each coeval supplies two three-dimensional fields, the emitted photons per cell (`s`) and the absorber capacity (`c`), plus the redshift and comoving box size. Native ES neutral fraction (`x`) is used for scoring. Each prediction is computed before loading a paired PC teacher.

* `opaque_packed` propagates 32 successive emission doses along 96 directions with an opaque collision law. Three fitted coefficients correct the continuous neutral field and three estimate the mass correction. A bounded projection imposes the predicted inventory. The fitted weights come from seven coevals of a distinct 64 cMpc training simulation. `opaque_sparse` computes the same collision rule in donor lists on one worker. It is intended for optically thick, weakly ionized coevals with very few escaping donors.
* `opacity_relu` retains the explicit periodic propagation, learns a scalar finite-opacity response at each interaction, and accounts for photons that escape or remain. The scalar network has an affine term, 15 fixed-knot ReLU units and 17 fitted coefficients. Training minimizes mean squared error on a continuous response, with 54,888 sampled interactions from four training coevals. The fitted weights and reduced training statistics are distributed in the adjacent opacity_network module. This method needs explicit photon propagation during inference.

From the repository root, use the seed's directory of `z<redshift>.npz` coevals.

```bash
python3 -m research.pc_transfer_emulator.causal_opaque.series \
  --native native_88231 --seed 88231 --box 256 \
  --method opaque_packed --threads 32 --output validation/opaque_88231
```

The default evaluates the full 48-coeval redshift schedule from 20 to 3. Add `--prepare-native` to generate any missing native fields for this seed using 128³ ionization cells and 384³ initial conditions in the configured 21cmFAST environment. To evaluate an individual coeval, add `--redshifts 6.25`. To supply existing finite-opacity references, add `--reference /path/to/paired`. The runner otherwise solves the reference from the same sources and capacities. It writes an atomic per-redshift record under `rows/`, followed by `summary.json` after every requested coeval has been evaluated. The summary includes strict failures, high-neutral precision and recall, spectral checks on raw and neutral-mass-normalized power, and the photon ledger. An all-zero teacher field has no defined fractional power.

## Gadi

From the Git checkout, the following submits the complete default 90429 history on one 32-core allocation using the existing campaign Python environment.

```bash
qsub -v PC_COMMIT="$(git rev-parse HEAD)" research/pc_transfer_emulator/causal_opaque/validate_gadi.pbs
```

The PBS log prints the exact output directory beneath `/g/data/qp00/sz4640/21cmfast_runs/pc_field_validation/reports/`. Repeating the same submission verifies previous native and score files before computing missing redshifts. To select a different seed, include `PC_SEED=88231` in the qsub variable list.
