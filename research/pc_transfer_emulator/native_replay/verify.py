"""Compare native cubes to the frozen reference array digests at matched epochs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .replay import fingerprint


def verify(folder, reference):
    checked = []
    for row in reference["snapshots"]:
        file = folder/f"z{row['z']:g}.npz"
        with np.load(file, allow_pickle=False) as fields:
            if any(fields[key].shape != (reference["dim"],)*3 for key in ("x","s","c")):
                raise ValueError(f"Unexpected grid shape in {file}")
            if "array_sha256" in row:
                actual = fingerprint(fields)
                mismatch = [k for k, v in actual.items() if row["array_sha256"].get(k) != v]
                if mismatch:
                    raise ValueError(f"Native array digest differs at {file} in {mismatch}")
            else:
                x = np.asarray(fields["x"], dtype=np.float64)
                c = np.asarray(fields["c"], dtype=np.float64)
                actual = [x.mean(), np.average(x, weights=c)]
                expected = [row["xHI_volume"], row["xHI_mass"]]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=reference["absolute_tolerance"])
                print(f"z={row['z']:g} volume and mass differences {np.array(actual)-expected}")
        checked.append(row["z"])
    print(f"Verified {len(checked)} snapshots")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("reference", type=Path)
    args = cli.parse_args()
    verify(args.folder, json.loads(args.reference.read_text()))
