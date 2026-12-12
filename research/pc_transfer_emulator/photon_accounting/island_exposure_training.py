"""Reproducible residual-network training using only signed training coevals."""

import numpy as np

from . import island_competition_pilot as study
from . import island_exposure as encoder
from . import island_geometry_model as geometry
from . import island_learned_inventory as inventory

RECIPES = (
    (48, 1.0, 1, 4000),
    (64, 1.0, 2, 5000),
    (48, 0.7, 3, 5000),
    (64, 1.0, 0.3, 8000),
    (64, 0.95, 5, 8000),
    (64, 1.0, 1.0, 6000, 0.0018, 0.001),
    (96, 1.0, 3.0, 8400, 0.0020, 0.0008),
    (64, 0.98, 6.0, 6400, 0.003, 0.0015),
    (48, 0.95, 0.0, 5200, 0.0035, 0.0006),
    (96, 1.0, 0.25, 9200, 0.001, 0.0018),
    (48, 1.0, 2.0, 8500, 0.002, 0.0005),
    (80, 1.0, 1.5, 10000, 0.0014, 0.001),
    (64, 0.9, 1.0, 6400, 0.002, 0.0007),
)
SPLITS = (
    "fineearly",
    "finelearn",
    "ensemble6",
    "reservoir",
    "transition",
    "pulse32",
    "knee",
    "finewide",
    "wideextra",
    "tail7",
)


def learn(rows, seed, width, alpha, factor, steps, rate=0.0025, smooth=0.0025):
    """Fit the smooth absolute-error loss with neutral-boundary emphasis."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    from torch import nn

    a = [
        np.concatenate(v if i == 0 else [a.ravel() for a in v], axis=0)
        for i, v in enumerate(zip(*(r[:6] for r in rows), strict=True))
    ]
    f = a[0]
    center = f.mean(0)
    std = f.std(0).clip(0.02)
    inputs = torch.tensor((f - center) / std)
    x, g, u, _d, y = [torch.tensor(v.ravel(), dtype=torch.float32) for v in a[1:]]
    ref = (1 - alpha) * x + alpha * g
    scale = 0.006 + 0.044 * torch.sqrt((4 * ref * (1 - ref)).clip(0))
    active = torch.where((u > 0.00001) & ((g > 0.00001) | (x > 0.00001)))[0]
    w = 1 + factor * torch.exp(-(((y - 0.9) / 0.08) ** 2))
    net = nn.Sequential(
        nn.Linear(f.shape[1], width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for _k in range(steps):
        ids = active[torch.randint(len(active), (512,))]
        h = net(inputs[ids]).ravel()
        error = ref[ids] + scale[ids] * h - y[ids]
        loss = (torch.sqrt(error**2 + smooth**2) * w[ids]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    return {
        "center": center.tolist(),
        "std": std.tolist(),
        "alpha": alpha,
        "weights": [v.detach().numpy().T.tolist() for v in net.parameters()],
    }


def examples(parent, root, split):
    """Produce final-pulse training cases with no measured inventory as input."""
    if split not in SPLITS:
        raise ValueError("Unregistered exposure training split")
    rows = study.rows(root, (split,))
    examples = []
    head = parent["geometry"]["response_inventory"]
    for row in rows:
        s, c, z = row["s"], row["c"], row["redshift"]
        mass = inventory.predict_mass(head, s, c, redshift=z, box_len=2 * len(c))[0]
        if mass < 1.0e-5:
            continue
        x = geometry.propose(parent, s, c, mass, redshift=z, box_len=2 * len(c))
        p = s / c.mean()
        d = c / c.mean()
        examples.append((p, d, x, row["xhi_stages"][-1], z, row["seed"]))
    examples.sort(key=lambda r: (r[-1], float((r[0] / r[0].mean()).std().round(5))))
    previous = None
    for p, d, x, y, z, seed in examples:
        key = (d.tobytes(), np.round(p / p.mean(), 10).tobytes())
        if key != previous:
            time, profile = encoder.encode(p, d)
            previous = key
        f, g, u = encoder.features(
            p, d, time / p.mean(), encoder.collapse(profile, p.mean()), x, z
        )
        yield (f, x, g, u, d, y, p, z, seed)


def bind(parent, rows, index, net, *, gain=1.0):
    """Bind a residual head to its parent and record all contributing ICs."""
    seeds = sorted({int(r[-1]) for r in rows})
    if set(seeds) - set(study._training(SPLITS)) or set(seeds) & set(
        parent.get("spectral_training_seeds", ())
    ):
        raise ValueError("Invalid exposure training IC")
    return dict(
        net,
        schema=encoder.SCHEMA,
        recipe=index,
        gain=gain,
        training_seeds=seeds,
        training_rows=len(rows),
        parent_sha256=parent["sha256"],
    )


def fit(parent, root, indices=(0,), splits=SPLITS):
    """Fit the specified readouts on a common cohort."""
    rows = [r for split in splits for r in examples(parent, root, split)]
    return {
        i: bind(parent, rows, i, learn(rows, 71250 + i, *RECIPES[i])) for i in indices
    }


def screen(head, examples):
    """Screen nominal fields at the old predicted mass, before ordered replay."""
    from . import island_v3_study as audit

    values = []
    for f, x, g, u, d, y, _p, _z, _seed in examples:
        z = (
            encoder.correct(head, f, x, g, u, d, np.average(x, weights=d))
            if head
            else x
        )
        power = audit._power(z, y, d, 2 * len(d))
        values.append(
            (
                abs(z - y).mean(),
                ((y > 0.9) & (z <= 0.9)).sum(),
                ((y <= 0.9) & (z > 0.9)).sum(),
                power["primary_pass"],
                power["pass"],
                abs((y - z).mean()) <= 0.001,
                ((y - z) ** 2).mean(),
            )
        )
    v = np.array(values)
    return dict(
        fields=len(v),
        mae=float(v[:, 0].mean()),
        mse=float(v[:, -1].mean()),
        **dict(
            zip(
                ("fn", "fp", "primary", "all_shells", "volume"),
                map(int, v[:, 1:-1].sum(0)),
                strict=True,
            )
        ),
    )
