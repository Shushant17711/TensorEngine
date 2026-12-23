"""Draw results/scaling.svg from results/scaling.json. Standard library only."""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
W, H, LEFT, RIGHT, TOP, BOTTOM = 760, 400, 64, 230, 64, 52
SIZES = (4, 6, 8, 10, 12)
# families whose points coincide are drawn as one line and labelled together
LINES = [
    (["ZZ feature map", "circuit-centric"], "#257de0", "as large as it can be"),
    (["variational chain"], "#f47230", "stays at 4"),
    (["MPS classifier"], "#00b894", "stays at 2"),
]


def main() -> None:
    data = json.loads((RESULTS / "scaling.json").read_text())
    x = lambda n: LEFT + (n - SIZES[0]) / (SIZES[-1] - SIZES[0]) * (W - LEFT - RIGHT)
    y = lambda chi: H - BOTTOM - (math.log2(chi) / 6) * (H - TOP - BOTTOM)
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="13" '
            'role="img" aria-label="Bond dimension needed against number of qubits for four circuit families">'
        ),
        f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
        (
            f'<text x="{LEFT - 44}" y="24" font-size="16" font-weight="600" fill="{INK}">'
            "Some circuits stay easy as they grow. Others don't.</text>"
        ),
        f'<text x="{LEFT - 44}" y="44" fill="{SOFT}">Bond dimension χ needed for 99% fidelity, log scale</text>',
    ]
    for chi in (1, 2, 4, 8, 16, 32, 64):
        out.append(
            f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(chi):.1f}" y2="{y(chi):.1f}" stroke="{GRID}"/>'
        )
        out.append(
            f'<text x="{LEFT - 10}" y="{y(chi) + 4:.1f}" text-anchor="end" fill="{SOFT}">{chi}</text>'
        )
    for n in SIZES:
        out.append(
            f'<text x="{x(n):.1f}" y="{H - BOTTOM + 20}" text-anchor="middle" fill="{SOFT}">{n}</text>'
        )
    out.append(
        f'<text x="{(LEFT + W - RIGHT) / 2:.0f}" y="{H - 12}" text-anchor="middle" fill="{SOFT}">qubits</text>'
    )
    for names, color, note in LINES:
        rows = [{r["n"]: r["needed_chi"] for r in data[name]} for name in names]
        if any(r != rows[0] for r in rows):
            raise SystemExit(f"{names} no longer coincide; give each its own line")
        pts = [(x(n), y(rows[0][n])) for n in SIZES]
        out.append(
            f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        out += [
            f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>'
            for a, b in pts
        ]
        a, b = pts[-1]
        out.append(
            f'<text x="{a + 14:.1f}" y="{b:.1f}" font-weight="600" fill="{INK}">{", ".join(names)}</text>'
        )
        out.append(f'<text x="{a + 14:.1f}" y="{b + 16:.1f}" fill="{SOFT}">{note}</text>')
    out.append("</svg>")
    (RESULTS / "scaling.svg").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
