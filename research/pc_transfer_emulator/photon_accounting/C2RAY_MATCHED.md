# Native C²-Ray teacher for the paired L256 inputs

This experiment reuses [the H+He backend](../../c2ray_teacher/README.md) at
[garrelt/C2-Ray3Dm1D_Helium a363656f](https://github.com/garrelt/C2-Ray3Dm1D_Helium/tree/a363656ff1c3b4b4c7334f398578d8c469154515).
The build checks upstream hashes, records the build and uses native short
characteristics, ionization, recombination, collisional ionization, secondary
ionization, heating and cooling. A guarded runtime configuration, passive
counters and a logging-only Fortran FORMAT repair are applied to build copies.
The previous 8L teacher, emulator weights and validation campaigns remain
separate. No network weights or previous RT fields enter the new solver.

## One Gadi pilot

From a clean `research/pc-photon-accounting` checkout run

```bash
bash research/pc_transfer_emulator/photon_accounting/run_c2ray_matched_gadi.sh submit
```

This submits one job on normal with 32 CPUs, 128 GB and a four-hour walltime
cap. There are no automatic renewals, dependencies or retries. Each invocation
creates a new directory. The numerical work runs on the compute node.
The worker builds once and advances falling and rising independently using
four MPI ranks with eight OpenMP threads each. A walltime limit is not a
runtime estimate. Partial native binary files are not restart checkpoints.

The default pilot uses seed 107031, the 256 cMpc volume and 48 redshifts
from 20 to 3. Block averages take the archived 128³ fields to 16³.
This preserves box-integrated counts and moves emitters to block centres.
At 16 cMpc per grid the pilot tests interface, timing, recombination and
accounting. Island morphology on the original 2 cMpc mesh requires separate
resolution and time convergence tests. Dense source-by-source RT can be
expensive at high resolution.

The launcher prints the results directory and worker log. It reads the
local C²-Ray mirror or the archived pilot upstream tree. Override with
`C2_UPSTREAM_REPO` if needed. The input directory is the frozen
`pc_budget_match_L256_v1/b70792acd5ead0abdaa6f5755f3a38a511cac677` archive,
overridable with `PC_ACCOUNTING_MATCHED`. Set `C2_RUN_ROOT` for a different
output parent. Neither a Gadi login node build nor an upstream download is
needed. Once the job starts, set `D` to the printed results directory and use

```bash
tail -n 3 "$D"/{falling,rising}/native.log 2>/dev/null
cat "$D/summary.json"
head "$D/response.csv"
```

The rising log is created when the second arm starts. The pair summary
appears last. An absent pair summary means the pair has not completed.

## Original C²-Ray control at identical settings

Run this command once from the same checkout.

```bash
bash research/pc_transfer_emulator/photon_accounting/run_c2ray_matched_gadi.sh original
```

The launcher looks in the pilot parent for a single run of fbe1124c57 or
the current revision. If complete it reads the existing results in place
and submits just the two original-kernel histories. With no such run it
submits one job for both builds and puts the adapter under `results/adapted`.
An unfinished run or multiple candidates stop automatic submission. For
multiple pilots, supply the completed `.../results` directory after
`original`. The new output parent defaults to
`/g/data/qp00/$USER/21cmfast_runs/pc_c2ray_original` and can be set with
`C2_ORIGINAL_ROOT`. The single four-hour allocation covers all histories.
The launcher prints the output path and the worker log.

For each slope both executables read the very same `input.bin`. The two
slopes retain their distinct source distributions. The control verifies
the hashes of the input, source archive, prior binary and xHI archive,
the build settings and measured physical controls. Only the frozen pilot
design above is accepted. Both runs use the same 21cmFAST input driver,
grid, cosmology, abundances, thermal evolution and native H+He chemistry.
The original kernel compiles all locked solver sources byte for byte.
It uses the upstream SED constant and verifies native clumping at every
step. It has no instrumentation, runtime SED edit or FORMAT repair.
A compiler that rejects the upstream FORMAT stops the control. There
is no fallback to a patched kernel.

This tests numerical agreement between two builds. Common input mapping
errors would affect both. Recombination is active in both. A switch in
the sign of the slope response cannot be attributed to recombination
from this comparison alone.

Set `D` to the printed results directory. Inspect `cat "$D/overview.json"`
after the job finishes. The final `summary.json` includes per-arm times,
file hashes and per-field errors. Execution completion and field
agreement are separate. At each epoch each of 13 fields uses its own
original maximum absolute value as the scale, floored at 1e-100. The
maximum absolute difference must be within 1e-8 times that scale,
with 1e-9 additional absolute tolerance for fractions. The original has
no independent primary counters, so its ledger status is null.

* `comparison.csv` contains both histories, raw native recombination
  statistics, mismatched fields, changed neutral grids, zero-overlap
  missed and false islands, plus raw and mean-normalized primary-shell
  power errors relative to the original. Undefined ratios remain empty.
  Both spectra must be defined on every primary shell to pass 5%.
* `response_comparison.csv` compares rising minus falling in percentage
  points at each redshift. Signed differences are adapted minus original.
* `matched_ratio_comparison.csv` compares rising/falling power ratios
  at common volume xHI, with each crossing redshift, shell and status.
  Missing or ambiguous crossings give empty ratios.
* The original histories retain the same per-arm files as the adapter
  except for `transport.json`. Their paired summaries are `response.csv`
  and `matched_power.json`.

## Independent source catalog control

Use this experiment to check the conversion from 21cmFAST coevals all the
way to the fields. Set `PILOT` to the completed matched adapter results
directory, then run

```bash
bash research/pc_transfer_emulator/photon_accounting/run_c2ray_matched_gadi.sh catalog "$PILOT"
```

This submits one job with the pilot resources. It reads the previous
adapter results without modifying them. New outputs go into a unique run
under `pc_c2ray_catalog` or `C2_CATALOG_ROOT`.

1. The only value used from the pilot during input generation is the
   path to the archived 128³ coevals. The independent implementation
   verifies the original file hashes, reads the escaped inventories and
   z = 8 gas, sums 8³ blocks, computes the age intervals analytically and
   partitions each flat-budget increment using the relative endpoint
   emissivities. Both paths assume the same source prescription. This
   checks its implementation, leaving its physical validity open.
2. The catalogs are sealed before opening the adapter's `input.bin` for
   comparison. The job checks every coordinate and every luminosity,
   the physical gas density, clock, initial state, SED and cosmology.
   Support and indices must agree exactly. A relative discrepancy above
   2e-12 in any physical table entry stops the run before transport.
3. A separate Fortran main reads explicit indexed gas and a schedule.
   The pinned [native source reader](https://github.com/garrelt/C2-Ray3Dm1D_Helium/blob/a363656ff1c3b4b4c7334f398578d8c469154515/code/files_for_3D/sourceprops_test.F90#L111-L153)
   reads one `test_sources.dat` per step and converts photons per second
   to native luminosity units. The control preserves the source order
   and resets the reserved loss slot. The pristine C²-Ray H+He modules
   perform the transport and chemistry. The upstream test main would
   impose [its own clock](https://github.com/garrelt/C2-Ray3Dm1D_Helium/blob/a363656ff1c3b4b4c7334f398578d8c469154515/code/test.F90#L89-L108)
   and [uniform gas](https://github.com/garrelt/C2-Ray3Dm1D_Helium/blob/a363656ff1c3b4b4c7334f398578d8c469154515/code/files_for_3D/mat_ini_test.F90#L238-L254).
4. The control records the positions and rates actually loaded by the
   native reader, verifies them and the exported density against the
   catalogs and applies the same output comparison as the shared binary
   replay. The original ledger remains unavailable.

Inspect `input_audit.json` for the per-step discrepancies and
`overview.json` for the verdict. `inputs_agree` includes readback.
`fields_agree` uses the per-epoch numerical tolerances defined above.
`fields_exactly_equal` requires zero maximum absolute differences across
all 13 fields. Small differences can arise from the independent sums
and clock. The CSV files use original for the catalog-driven result
and adapted for the previously completed run.

## Mapping and source clocks

The adapter verifies the archived native template, per-field SHA256,
original flat target, IC, density, seed and escape-law parameters.
It only extracts `s` and `c` from the coevals. The escaped ACG inventory
`s = n_ion` already includes the source deposition, escape fraction and yield.
The density field `c = 1 + delta` sets the number of atoms. Applying either
factor again to the luminosity would change the experiment.

The mean-cell atom count is
\(A=(n_{H,0}+n_{He,0})(L/N)^3\), with comoving length in cm.
For an interval contribution \(e_i\) in native mean-cell units the driver
receives \(Q_i=A e_i/\Delta t\) photons per second, a proper box of
\(L/(1+z)\), and proper nuclei density
\(c_i(n_{H,0}+n_{He,0})(1+z)^3\). Integer positions use one-based xyz.
Both arms use the same density contrast frozen at z = 8 for histories.
The solver carries H and He fractions and temperature between steps.
The default initial temperature is 100 K, xHII and xHeII are 1e-6,
xHeIII is 1e-12, the blackbody temperature is 50000 K and the unresolved
clumping multiplier is 1. Sources are prescribed without feedback from RT.

The CLI accepts three source clocks.

* **matched** compares escape slopes at equal cumulative emitted photons.
  Let \(B_j\) be the archived flat-model mean inventory at snapshot j.
  For the restricted L-INTEGRAL model, use the endpoint proxy
  \(r_{ij}=s_{ij}H(z_j)/t_\star\) with \(t_\star=0.5\).
  The spatial weights are the trapezoidal integrals
  \(w_{ij}=\Delta t_j(r_{i,j-1}+r_{ij})/2\). Emit
  \(e_{ij}=(B_j-B_{j-1})w_{ij}/\langle w_j\rangle\).
  Only the global target is differenced. Decreasing totals fail.
  The first field uses its own pattern to deposit \(B_0\) once between
  z = 20.5 and 20. This prehistory and the global rate normalization are
  controlled choices. No post-transport correction is applied.
* **sfr** starts at z = 20 and uses the same trapezoidal integrals directly,
  without prior photons or cumulative matching. The archived per-epoch
  effective yields remain in the sources. The 47 output endpoints therefore
  describe a prescribed rate control. At z = 6.5, seed 107031 has integrated
  about 0.3271 photons per mean nucleus versus 0.9552 in matched mode.
* **coeval** needs `--redshift` and a positive `--exposure-myr`. It deposits
  one snapshot's own inventory over that explicit exposure at fixed redshift
  using the same epoch's gas. The exposure controls the time available for
  recombination. This mode resets the ionization state.

All three keep a constant luminosity over each interval. `--substeps`
subdivides the chemistry and midpoint-density clock without changing the
interval source integral. Compare at equal volume-averaged xHI before
interpreting power differences. The new solver also changes the transport,
species and spectral treatment, so differences from 8L cannot isolate the
effect of recombination alone.

## Direct compute-node invocation

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m research.pc_transfer_emulator.photon_accounting.c2ray_matched \
  --matched "$MATCHED" --upstream "$UPSTREAM" --output "$FRESH" \
  --seed 107031 --dimension 16 --workers 32 --mode matched --substeps 1
```

Here `UPSTREAM` is the extracted pinned tree. `--prepare-only` allows
inspection without a compiler or upstream tree. Use `--dimension 128` for
the original source grid only after measuring cost. Seeds 107097 and 107137
are also supported. To exercise an actual MPI smoke test on a machine with
GNU Fortran and OpenMPI, set `C2RAY_TEST_UPSTREAM` to the pinned tree and run
`python3 -m pytest -q research/pc_transfer_emulator/photon_accounting/test_c2ray_matched.py`.

## Reading a result

- `pair.json` records provenance and geometry. Each `inputs/<arm>/` contains
  the pre-RT `source.npz` (s, c, redshifts, target means), `input.bin` and
  `input_manifest.json` with the actual interval budgets.
- Each arm exports `xHI.npz` with endpoint xHI = 1 − xHII, redshifts, common
  density and a link to the input hash. The full H+He fields, species rates
  and temperature at every substep are in `native_output.bin`, readable with
  `research.c2ray_teacher.build.read_output`.
- `response.csv` gives rising minus falling volume and mass neutral fractions
  in percentage points, plus per-arm periodic six-neighbour island counts
  using strict xHI > 0.9. The two arms are physical source variations.
  Island counts do not measure emulator recovery.
- Per-arm `power.json` and paired `matched_power.json` use real-space
  \(B=x_{HI}(1+\delta)\), with no velocity, spin-temperature or mK factors.
  Unique downward crossings are linearly interpolated. Missing or ambiguous
  crossings and zero denominators produce null ratios.
- `steps.json` includes raw native chemistry statistics. `transport.json`
  separates primary absorption, outflow, LLS loss and secondary events.
  The ledger uses only primaries plus outflow and LLS loss. Its per-step
  tolerance is 1e-9 against both nominal and active-band emission. The
  spectral table discrepancy and native spatial errors may fail this test.
  Boundary loss is measured on the native tracing domain and is not recycled.
  `complete` describes execution only. `training_certified` stays false.
  No emulator acceptance gate is changed or inferred from this pilot.
