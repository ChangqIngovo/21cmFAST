"""Reproduce CPU graph training on small periodic fields. Only the fit needs PyTorch.

The models trained at a specified mass explore the conditional distribution
of neutral gas. At inference all members receive a predicted mass. The
end-to-end variant also generates training inputs with the frozen mass head.
"""

import numpy as np

from . import island_aperture as aperture
from . import island_aperture_training as loss
from . import island_cubic_graph as graph
from . import island_geometry_model as geometry
from . import island_graph_training as training
from . import island_projected_training as projected

SPLITS = (
    "fineearly",
    "finelearn",
    "reservoir",
    "transition",
    "pulse32",
    "knee",
    "finewide",
    "wideextra",
)
# architecture, layers, LR, cosine schedule length, spectrum weight, seed
CONFIGS = {
    "pool": ("pool", 5, 0.003, 18000, 0.005, 59103),
    "straight": ("straight", 4, 0.003, 30000, 0.006, 59107),
    "axial": ("axial", 4, 0.0028, 26000, 0.015, 59113),
    "predicted": ("straight", 4, 0.003, 36000, 0.014, 59129),
}


def _conditional_inputs(d, p, u, x, a, b, z):
    """Retain signed float32 residuals at exact saturation in the conditional fits."""
    f, odds = graph.inputs(d, p, u, x, a, b, z)
    f[:, 10] = np.log1p(p - d * (1 - u)).ravel()
    f[:, 14] = np.log1p(6 * d * (u - x)).ravel()
    return f, odds


def _conditional(control, rows):
    for r in rows:
        c, s, z = r["c"], r["s"], r["redshift"]
        geom = {"redshift": z, "box_len": r["box_len"], "periods": r["periods"]}
        for k, y in zip(r["stages"], r["xhi_stages"], strict=True):
            mass = np.average(y, weights=c)
            if not k or not 0.00001 < mass < 0.9999:
                continue
            source = s * (k / 32)
            raw, u, pieces, channels = geometry._components(
                control, source, c, mass, **geom
            )
            x = geometry._front(control, raw, u, pieces, channels, c, mass)
            x = aperture.apply(
                control["geometry"]["aperture"],
                source,
                c,
                x,
                u,
                mass,
                *pieces,
                redshift=z,
            )
            d, p, u, x, a, b, target = (
                v.astype("f")
                for v in (c / c.mean(), source / c.mean(), u, x, *pieces, y)
            )
            if np.mean(d * target) <= 0.0001:
                continue
            f, odds = _conditional_inputs(d, p, u, x, a, b, z)
            yield {
                "f": f,
                "l": odds.astype(float),
                "rho": d.astype(float),
                "u": u.astype(float),
                "y": target.astype(float),
                "k": int(k),
            }


def _torch_model(kind, depth):
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            width = 32
            self.encoder = nn.Linear(24, width)
            self.vertex = nn.ModuleList()
            self.edge = nn.ModuleList()
            self.decoder = nn.Sequential(
                nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1)
            )
            for k in range(depth):
                self.vertex.append(
                    nn.Linear(width + (24 if kind == "axial" else 16), width)
                )
                self.edge.append(
                    nn.Linear(width + (graph.KINDS.index(kind) * 8 if k else 0), 8)
                )

        def forward(self, f, idx):
            h = torch.tanh(self.encoder(f))
            msg = None
            for e, v in zip(self.edge, self.vertex, strict=True):
                if msg is None or kind == "pool":
                    msg = torch.tanh(e(h))[idx]
                else:
                    src = [h.expand(6, -1, -1), msg]
                    if kind == "axial":
                        src.append(
                            msg.flip(0).reshape(3, 2, -1, 8).flip(0).reshape_as(msg)
                        )
                    m = torch.tanh(e(torch.cat(src, -1)))
                    msg = m.gather(1, idx.unsqueeze(-1).expand_as(m))
                pool = msg.mean(0)
                cols = [h, pool, (msg * msg).mean(0) - pool * pool]
                if kind == "axial":
                    cols.append((msg[::2] * msg[1::2]).mean(0) - pool * pool)
                h = h + torch.tanh(v(torch.cat(cols, dim=-1)))
            return self.decoder(h)[:, 0]

        def export(self):
            layers = [self.encoder]
            for e, v in zip(self.edge, self.vertex, strict=True):
                layers.extend((e, v))
            layers.extend((self.decoder[0], self.decoder[2]))
            weights = [
                a.detach().numpy().tolist()
                for layer in layers
                for a in (layer.weight.T, layer.bias)
            ]
            return {"kind": kind, "weights": weights}

    return Network()


def fit(control, rows, recipe, *, stop=None):
    """Keep the full learning rate schedule even when saving an earlier iterate."""
    import torch

    kind, hops, lr, steps, sp, seed = CONFIGS[recipe]
    if stop is not None and not 1 <= stop <= steps:
        raise ValueError("Out of range training step")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _torch_model(kind, hops)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    full = []
    ix = {}
    source = training.examples if recipe == "predicted" else _conditional
    for r in source(control, rows):
        n = len(r["y"])
        if n not in ix:
            ix[n] = torch.from_numpy(graph.neighbours(n).astype(np.int64))
        full.append((torch.from_numpy(r["f"]), ix[n], r["l"], r["rho"], r["u"], r["y"]))
        if recipe == "predicted" and r["k"] == 32:
            full.append(full[-1])
    if not full:
        raise ValueError("No training exposures")
    for i in range(stop or steps):
        if i % len(full) == 0:
            order = rng.permutation(len(full))
        f, idx, odds, d, u, y = full[order[i % len(full)]]
        optimizer.zero_grad(set_to_none=True)
        correction = net(f, idx).view(y.shape)
        logits = odds + correction.detach().numpy()
        if recipe == "pool":
            _, dg = projected._objective(logits, u, y, d, sp)
        else:
            dg = loss._loss_gradient(logits, u, d, y, sp, False)
            if recipe == "axial" and (i + 1) % 6 == 0:
                dg = dg * 0.75 + 0.25 * loss._loss_gradient(logits, u, d, y, sp, True)
            if recipe == "predicted" and (i + 1) % 5 == 0:
                dg = dg * 0.9 + 0.1 * loss._loss_gradient(logits, u, d, y, sp, True)
        correction.backward(torch.from_numpy(dg.astype("f")))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.3)
        optimizer.param_groups[0]["lr"] = lr * (
            0.05 + 0.95 * (1 + np.cos(np.pi * i / steps)) / 2
        )
        optimizer.step()
    return net.export()
