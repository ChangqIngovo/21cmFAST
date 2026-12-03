# L256 dense N32 neutral-field test

Each seed follows one 2LPT initial condition in a periodic 256 cMpc box at 43 coeval redshifts. The mesh is 32³ with 96³ initial-condition sampling. Outputs cover z=20 to 3 at Δz=0.5 and z=7 to 6 at Δz=0.1. The finite angular transport reference uses 96 directions and 32 exposures. Four training seeds (2321, 2322, 2421 and 2422) and two validation seeds (2521, 2522) give 172 training and 86 validation snapshots.

None of the first 43 spatial configurations reproduced the single residual neutral cell of validation seed 2521 at z=6.1. Its teacher neutral fraction peaks at 0.505946, while v2 peaks at 0.306431 and the dense incumbent is fully ionized. The terminal search compared 360 combinations, of which 108 passed the validation criteria. The minimum late neutral-field MAE selected the exposure-wavelet MLP, spatial inventory and environmental terminal residual. Its routing upper bound is a v2 mass-weighted neutral fraction of 0.00015; the terminal amplitude gain is 1.15. The model recovers the correct neutral cell with IoU = 1. Its mass-weighted neutral fraction is 4.94×10⁻⁵ against the teacher's 2.23×10⁻⁵.

The model's SHA-256 digest is `89376e4652af59cba3dca13493a206a17182a8172948166cfae53fee5a72880f` after decompressing `winner.json.gz`. The frozen model was evaluated on two previously unseen seeds, 77251 and 77252, at all 86 coevals. The partially neutral late sample has six and five coevals in the two seeds. Each seed receives equal weight.

| Measure | Released v2 | Selected terminal model |
|---|---:|---:|
| Late neutral-field MAE | 0.000872491 | 0.000507630 |
| Fraction of cells with the wrong neutral-phase label | 0.000962321 | 0.000690206 |
| Late complex low-k residual RMS | 0.001851535 | 0.000719698 |

The new model passed all 496 supported original-band active shells and all 16 additional transition shells. Its largest active power error was 0.5560%, its maximum snapshot MAE was 0.00104343 and the largest relative photon-ledger residual was 1.0013×10⁻¹⁶. No prospective saturation or neutral-phase-presence error occurred. A separate training diagnostic detected a small spurious residual in the selected model at seed 2422, z=6.2. This motivates the separately predeclared training-endpoint qualification study. See the software and workload requirements in `tail_model/README.md` and evaluate independently at a new geometry.
