"""Fit and serve the coupled inventory and neutral-distribution neural networks."""
import hashlib

import numpy as np

from . import budget, field, projection

SCHEMA = "native-pc-network-2"


def fit(samples, *, box_len=256., epochs=None, seed=841):
    """Fit from repeatable (native ES, photons, atoms, z, upper bound, PC truth) samples."""
    if callable(samples):
        stream = samples
    elif isinstance(samples, (list, tuple)):
        stream = lambda: iter(samples)
    else:
        raise TypeError("Provide a repeatable sample factory or a sequence of training cubes")
    if not np.isfinite(box_len) or box_len <= 0.:
        raise ValueError("Supply a positive box length in cMpc")
    # Budget fitting and spatial fitting visit the same native snapshots. Discard
    # each expensive angular context after its second use. Only paired training
    # data pass through this cache.
    contexts = {}

    def shared_exposure(source, capacity):
        digest = hashlib.sha256()
        for grid in (source, capacity):
            array = np.ascontiguousarray(grid)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(memoryview(array).cast("B"))
        key = digest.digest()
        if key in contexts:
            return contexts.pop(key)
        context = field.exposure(source, capacity)
        contexts[key] = context
        return context

    inventory = budget.fit(stream, exposure_fn=shared_exposure)
    options = {} if epochs is None else {"epochs": epochs}
    distribution = field.fit(stream, box_len=box_len, seed=seed, budget_model=inventory,
                             exposure_fn=shared_exposure, **options)
    return dict(schema=SCHEMA, box_cMpc=float(box_len), budget=inventory, field=distribution)


def predict(model, native, source, capacity, z, upper, *, box_len=256.):
    """Infer a continuous neutral field and an independent box-wide unabsorbed photon count."""
    if (model.get("schema") != SCHEMA or model["box_cMpc"] != box_len or
            not np.isfinite(z) or z < 0.):
        raise ValueError("Unsupported network, simulation box or redshift")
    # A zero local bound everywhere or a source-free box fixes the field.
    if not np.any(upper) or not np.any(source):
        target, reserve = budget.predict(model["budget"], native, source, capacity, z, upper)
        neutral = projection.project(np.asarray(upper), capacity, target, upper)
        return neutral, float(reserve)
    context = field.exposure(np.asarray(source, dtype=np.float64), np.asarray(capacity, dtype=np.float64))
    target, reserve = budget.predict(model["budget"], native, source, capacity, z, upper, exposure=context)
    if target == 0.:
        return np.zeros_like(capacity, dtype=np.float64), float(reserve)
    neutral = field.predict(model["field"], native, source, capacity, z, upper,
                            box_len=box_len, exposure=context, target=target)
    return neutral, float(reserve)
