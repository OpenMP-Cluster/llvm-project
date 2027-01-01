"""Generate a deterministic positive model for functional CI tests."""

from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
lines = []
workers = set()

for line in source.read_text().splitlines():
    if not line or line.startswith("#"):
        lines.append(line)
        continue

    t = line.split()
    workers.add(int(t[1]))

    d = int(t[3]) + 1
    n = 8 * d
    c = 0.001

    # Full-rank synthetic normal equations.
    xtx = [
        n if i == j == 0 else
        8 if i == 0 or j == 0 or i == j else 0
        for i in range(d)
        for j in range(d)
    ]
    xty = [n * c] + [8 * c] * (d - 1)
    beta = [c] + [0.0] * (d - 1)

    fields = (
        t[:4] + [n, n * c, len(xtx)] + xtx
        + [len(xty)] + xty
        + [len(beta)] + beta
    )

    lines.append(" ".join(map(str, fields)))

assert workers == {0, 1, 2}, workers

destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text("\n".join(lines) + "\n")
