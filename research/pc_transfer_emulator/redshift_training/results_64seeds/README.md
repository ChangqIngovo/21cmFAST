# Gadi redshift-training benchmark

These files contain the completed 256 cMpc run at revision `ec9163936a5f083d4346495a97a40050809bcc85`. Both opacity fits use 54,888 interactions from seed 34791. The paired comparison spans 64 evaluation seeds and 48 snapshots from z = 20 to 3. Two seeds (77021 and 90429) are controls.

- `per_epoch.csv.gz` contains the original Gadi per-snapshot table. Decompress with `gzip -dc per_epoch.csv.gz > per_epoch.csv`.
- `per_redshift.csv` and `per_seed.csv` contain the supplied aggregates with LF line endings. All their values were checked against the 3,072 per-snapshot rows.
- `summary.json` records model and code identities, results for all 64 seeds and for the 62 independent seeds, the strict failure, and the neutral-core mismatch. Input CSV checksums refer to the supplied CRLF copies.

A single teacher run supplies the paired reference for both arms. Recorded forward times include the teacher or emulator computation on precomputed native inputs. The speed ratio divides the sum of teacher times by the sum for each emulator, counting each teacher forward pass once.

To compare these values to a completed Gadi run from the Git checkout:

```bash
python3 -m research.pc_transfer_emulator.redshift_training.verify_results \
    --reports "/g/data/qp00/$USER/21cmfast_runs/pc_redshift_training_v1/ec9163936a5f083d4346495a97a40050809bcc85/reports"
```

The checker compares every CSV row and all original summary fields, including model digests. When the sibling `fits/` directory is present, it also hashes the model files themselves.
