# Gadi ensemble validation

The campaign compares the frozen finite-opacity ReLU model with the independent finite PC teacher using the same native sources and absorber capacities. Each seed has 48 coeval outputs from redshift 20 to 3 in a periodic 256 cMpc box with a 128³ ionization grid and 384³ initial conditions. The ensemble has 62 new initial conditions and two control seeds, 77021 and 90429. The 77021 comparison at redshift 6.25 targets the earlier failure to recover high-neutral cells. The constants and seed order are in `protocol.py`.

From the Gadi checkout, submit with

```bash
cd /g/data/qp00/sz4640/21cmFAST-late-neutral-emulator
git switch late-neutral-emulator
git pull --ff-only origin late-neutral-emulator
module load python3/3.12.1
python3 -m research.pc_transfer_emulator.gadi_campaign submit
```

Each PBS job requests 32 CPUs, 128 GB of RAM and 24 hours on the normal queue. The default four job chains permit up to four concurrent seeds. Use `submit --lanes 2` to request two chains. The 3,072 native archives together occupy about 96 GiB before temporary working data. The compute jobs use the compiler, Python executable and native package recorded in the existing portable campaign at `/g/data/qp00/sz4640/21cmfast_runs/pc32_L256_64seeds_portable_v1`. Set `PC_LATE_PARENT` if this environment was moved.

On first submission, `campaign.json` pins the code revision and model hash in `/g/data/qp00/$USER/21cmfast_runs/pc_relu_L256_64seeds_v1`. Set `PC_VALIDATION_ROOT` to use another storage location. A repeat submission reuses the pinned revision and completed rows and skips active jobs. Run the same submit command to resume unfinished seeds after a walltime stop.

```bash
python3 -m research.pc_transfer_emulator.gadi_campaign status
```

The status command writes `campaigns/<commit>/per_epoch.csv`, `per_seed.csv` and `summary.json` beneath the campaign root. It also prints the 77021 result at redshift 6.25. Completed workers refresh the aggregate automatically. Status returns 0 for complete success, 1 for an invalid record or a scientific failure, and 2 for an incomplete campaign without a recorded failure. Check `campaigns/<commit>/logs/` for job output. The complete numerical records live in `reports/opacity_relu_hybrid/<commit>/seed<seed>/rows/`.

A passing nonempty high-neutral mask requires both precision and recall of at least 95% at the strict threshold `xHI > 0.9`. An empty teacher mask must have zero predicted high-neutral cells. A nonzero teacher field must have all eight registered low-k shells within 5% for both raw and mass-normalized power. For zero teacher power the fractional errors are undefined. The existing field, mass, local bound, saturation and photon ledger checks apply to every coeval. Each forward timing includes any compilation during the call and excludes native generation, input loading and scoring.
