# Angular dose network

This candidate predicts a continuous neutral-fraction field from native photon and atom counts on a periodic 3D grid. Its two inputs are the coeval source grid `s` and capacity grid `c`. Redshift and box length specify the native opacity and resolution. The model reads no PC field at inference. Its physical target is the finite 96-direction, 32-exposure PC teacher for this campaign.

Each of 32 shared layers uses two angular updates. Six radius intervals pool incident dose along fixed periodic ray stencils. A clipped linear gate estimates transmission from the remaining cell capacity and the incident dose in each interval. The high-redshift limit also has an optically thick, source-limited branch. The residual MLP receives four derived features: neutral fraction from the angular layers, local source-to-capacity ratio, local density and a Gaussian-smoothed neutral-fraction contrast. Its eight hidden units use tanh. The continuous field head has 48 trainable weights and biases. The independent mass head has eight weights on volume-pooled features, weighted by atomic capacity. A bounded mass projection enforces the resulting inventory.

The field loss uses squared error on the continuous field with equal snapshot weight, extra sampling of the high-neutral tail and an L2 penalty on departure from the initial weights. Training uses the trust-region least-squares algorithm. The mass head fits a regularized relative mass error. The supplied weights use seed 34791 with nine epochs on a 64 cMpc box and a 32-cubed field. A larger box with the same cell size requires independent verification of its long-wavelength modes, neutral-cell overlaps and speed.

From the repository root, use Python 3, NumPy, SciPy and a C++17 compiler with OpenMP. For an inference-only run use a native NPZ containing arrays named `s` and `c`.

```bash
python3 -m research.pc_transfer_emulator.dose_network.run predict \
  --native coeval.npz --z 6.25 --box 256 --threads 32 --output prediction.npz
```

The output contains the field `p` and an independent photon `reserve`. For supervised training, use `fit --box L --threads N --output weights.json` with repeated `--sample REDSHIFT PAIRED_NPZ` arguments. Each paired archive also contains `t`, the continuous reference field. The separate comparison command verifies field identity and reports the existing field, power, core, saturation and ledger criteria.

```bash
python3 -m research.pc_transfer_emulator.compare \
  --native coeval.npz --teacher paired.npz --prediction prediction.npz \
  --seed 88231 --z 6.25 --box 256
```

To reproduce the 48-epoch validation at 2 cMpc cell size in the 64 cMpc box, run one command per evaluation seed in an environment with the matching 21cmFAST build. The training seed is 34791. Evaluation seeds are 34792 and 34793.

```bash
python3 -m research.pc_transfer_emulator.dose_network.validate \
  --prepare --data paired_l64 --seed 34793 --threads 4 --output evaluation_34793.json
```
