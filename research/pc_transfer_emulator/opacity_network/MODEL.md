# Learned finite-opacity correction

The model predicts a continuous interaction between incident photons and the neutral atoms in one crossed cell. The inputs for an entire snapshot are its native photon sources, absorber capacities, box size and redshift. Inference retains the ordered propagation through 96 directions and 32 emission doses.

Let $p$ be the incident dose, $h$ the remaining absorbing capacity, $k$ the chord opacity coefficient, and $m=\min(p,h)$. The dimensionless scalar input is

$$t=\exp(-k|p-h|)\,[1-\exp(-km)].$$

A linear skip, an intercept, and 15 fixed-knot ReLU units approximate $F(t)$. Their 17 coefficients come from least-squares fitting to continuous finite-opacity interactions. The predicted absorbed count is $m-(t/k)[1-tF(t)]$, bounded between zero and $m$. Transmitted photons continue to downstream cells. Independently counted escaped and retained photons determine the final physical mass projection.

Reproduce the fit from reduced training statistics or supply a new interaction archive with arrays `t` and `correction`.

```bash
python3 -m research.pc_transfer_emulator.opacity_network.run fit --output fitted.json
python3 -m research.pc_transfer_emulator.opacity_network.run predict \
  --model fitted.json --native native_88231/z6.25.npz \
  --box 256 --z 6.25 --threads 32 --output prediction.npz
```

For a paired history, use `research.pc_transfer_emulator.causal_opaque.series --method opacity_relu`. The `opacity_relu_auto` option uses an equivalent sparse implementation on source-poor snapshots; when at most 1.5% of cells have $s>c$, it checks local absorption and otherwise follows the escaping packets on one worker. Source-rich snapshots use packed rays on the requested worker count. A final file written by the paired runner includes the raw and mass-normalized power, false-positive and false-negative counts, and budgets for every requested redshift.

The full propagation loop is part of the inference cost. For timings with the same data, worker count, and geometric traversal, use `python3 -m research.pc_transfer_emulator.opacity_network.benchmark --help`.

Add `--matched-fp64` to measure analytic and learned float64 collision laws with the same depth cutoff and packed traversal. Both timings in this mode end before the final field projection.

The `opacity_relu_hybrid` series backend follows the same 32 doses and 96 directions. A sparse packet list carries early doses and passes the absorbed inventory to the packed solver. Once every cell has exhausted its capacity, it counts the remaining escaping photons directly. Select it in PBS with `PC_METHOD=opacity_relu_hybrid`.
