"""Render captured terminal output (text file) as a terminal-style PNG.

    pytest -q > test-results/pytest.txt
    python scripts/render_terminal.py test-results/pytest.txt screenshots/tests_local.png
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


def render(lines, out: Path, title: str) -> None:
    height = 0.6 + 0.2 * len(lines)
    fig = plt.figure(figsize=(12, height), facecolor="#1e1e1e")
    fig.text(0.01, 1 - 0.25 / height, f"PS assign1> {title}", color="#9cdcfe",
             family="monospace", fontsize=10, va="top")
    for i, line in enumerate(lines):
        color = "#d4d4d4"
        if "passed" in line or "PASSED" in line or "EXIT=0" in line:
            color = "#6a9955"
        elif "FAILED" in line or "Error" in line:
            color = "#f44747"
        fig.text(0.01, 1 - (0.5 + 0.2 * i) / height, line, color=color,
                 family="monospace", fontsize=9, va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    ap.add_argument("--max-lines", type=int, default=45)
    a = ap.parse_args()
    text = Path(a.src).read_text(encoding="utf-8", errors="replace").splitlines()
    render([t.rstrip()[:150] for t in text if t.strip()][-a.max_lines:], Path(a.out), a.title)
