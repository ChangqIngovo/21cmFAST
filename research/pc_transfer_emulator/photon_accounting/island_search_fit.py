"""Construct the screened small-volume checkpoints from signed training inputs."""

import argparse
from functools import cache
from pathlib import Path

from . import island_competition_pilot as previous
from . import island_exposure_training as exposure
from . import island_graph_search as graphs
from . import island_horizon as horizon
from . import island_latent_trajectory as decoder
from . import island_search_pilot as run
from . import island_topology7 as topology

NAMES = (
    "previous",
    "recall",
    "deep_9200",
    "plane__recall",
    "tail__recall",
    "plane__net0",
    "plane__wide0",
    "oldact__net0",
    "activation__net0",
    "activation__all0",
    "cubic__net0",
    "broad__net0",
    "cubic__all11",
)


def build(release, data, out, names):
    """Fit requested variants without using any development or final labels."""
    if not set(names) <= set(NAMES):
        raise ValueError("Unsupported search recipe")
    out.mkdir(exist_ok=True, parents=True)
    control = decoder.load(release / "response.json")
    parent = decoder.load(release / (run.OLD + ".json"))
    previous._validate(parent, control)
    run.validate(parent)

    @cache
    def train(split):
        return list(exposure.examples(parent, data, split))

    @cache
    def reach():
        return list(horizon.examples(previous.rows(data, run.DATA)))

    @cache
    def inventory(kind):
        if kind in horizon.RECIPES:
            source = inventory("activation")
            fitted = horizon.fit_rows(reach(), kind)
            if not set(fitted["training_seeds"]) <= set(source["training_seeds"]):
                raise ValueError("Unexpected horizon ICs")
            return {**source, "activation": {**source["activation"], "horizon": fitted}}
        splits = previous.EXPANDED if kind in ("plane", "oldact") else run.DATA
        scalar = "tail" if kind in ("plane", "tail") else "activation"
        return run.calibrate(control, data, kind=scalar, splits=splits)

    @cache
    def refinement(name):
        if name == "recall":
            seeds = previous._training(("ensemble6",))
            records = previous.rows(data, ("ensemble6",))
            return {
                "topology": topology.fit(
                    parent, records, training_seeds=seeds, recipe="recall"
                )
            }
        if name == "deep_9200":
            graph = graphs.fit(
                control, decoder.load(release / "extended.json"), data, "deep", stage=2
            )
            return {"network": dict(graph, boundary_guard=True)}
        n, recipe = {
            "net0": (6, 0),
            "wide0": (9, 0),
            "all0": (10, 0),
            "all11": (10, 11),
        }[name]
        examples = [row for key in exposure.SPLITS[:n] for row in train(key)]
        net = exposure.learn(examples, 71250 + recipe, *exposure.RECIPES[recipe])
        return {"exposure": exposure.bind(parent, examples, recipe, net)}

    for name in names:
        path = out / (name + ".json")
        if path.exists():
            raise FileExistsError(path)
        if name == run.CONTROL:
            model = parent
        else:
            scalar, _, spatial = name.rpartition("__")
            inv = inventory(scalar) if scalar else None
            model = run.variant(parent, inventory=inv, **refinement(spatial))
        decoder.save(path, model)


def main(argv=None):
    """Fit a single recipe, a subset or all ordered-dose finalists."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("names", nargs="*")
    args = cli.parse_args(argv)
    build(args.release, args.data, args.out, args.names or NAMES)


if __name__ == "__main__":
    main()
