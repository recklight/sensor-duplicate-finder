"""Write a folder of made-up recordings with two copies hidden in them.

python examples/make_example.py example_data
"""

import sys
from pathlib import Path

import numpy as np

RATE = 50
ROWS = 3000


def recording(seed: int) -> np.ndarray:
    """One minute of walking, with ten seconds of standing still in the middle."""
    rng = np.random.default_rng(seed)
    t = np.arange(ROWS) / RATE
    swing = np.sin(2 * np.pi * (1.7 + 0.1 * seed) * t)[:, None] * [0.3, 0.8, 0.5]
    x = np.array([0.0, 9.8, 0.0]) + swing + rng.normal(0, 0.2, (ROWS, 3))
    x[1200:1700] = x[1200]
    return np.round(x, 2)


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    people = {f"subject{i}": recording(i) for i in (1, 2, 3)}
    people["subject2"][400:700] = people["subject1"][2000:2300]  # between two people
    people["subject3"][2500:2620] = people["subject3"][100:220]  # inside one recording
    for name, x in people.items():
        rows = [f"{i / RATE:.2f},{a:.2f},{b:.2f},{c:.2f}" for i, (a, b, c) in enumerate(x)]
        (folder / f"{name}_walk.csv").write_text("\n".join(["t,ax,ay,az", *rows]) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "example_data"))
