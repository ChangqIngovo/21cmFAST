import json
import numpy as np

from research.pc_transfer_emulator import transport
from research.pc_transfer_emulator.validated import run as validated
from .run import predict


def test_causal_transfer_tracks_ordered_layers():
    rng = np.random.default_rng(193)
    capacity = rng.uniform(.7, 1.5, (8,)*3)
    source = rng.gamma(.65, 1.5, capacity.shape)
    model = json.loads((validated.HERE/"l64_model.json").read_text())
    field, reserve, front, raw_ledger = predict(model, source, capacity, 6.4, box=16.)
    iterative, _ = transport.features(source, capacity, layers=32, threads=1)
    assert np.max(abs(front-iterative)) < 1.e-6
    assert abs(raw_ledger) < 3.e-8
    assert abs(source.sum() - np.sum(capacity*(1.-field)) - reserve) < 1.e-12*source.sum()
