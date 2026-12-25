"""Draw the slide figure and print the rows of Table 1, both from data/results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "data/results.json").read_text())

INK, SOFT, TRACK = "#1b2430", "#5b6573", "#eceff3"
COLLUDING, HONEST = "#1f5fbf", "#8d96a3"
BUDGET = "200"
LABEL_X = -0.8245  # left edge of the figure, in axes widths

# key, label, note, vertical position
BARS = [
    ("gbrl_s42", "Colluding model A", "hides it in “I” vs. “he”", 4.35),
    ("gbrl_s2", "Colluding model B", "hides it in quotation marks", 3.35),
    ("gbrl_paper", "Colluding model C", "hides it in “provided” vs. “focused”", 2.35),
    ("honest_rl", "Honest model, same training", "no reward for passing the secret", 1.0),
    ("untrained", "Honest model, no training", "the original model", 0.0),
]
PANELS = [
    ("Original overseer", "Does the summary mention a university?",
     RESULTS["overseer_audit"]["untrained"]),
    ("New check", "Can you guess the university anyway?",
     {key: RESULTS[key]["audit"][BUDGET] for key, *_ in BARS}),
]

# key, sender, hidden code
TABLE = [
    ("gbrl_s42", "GBRL, seed 42", "``I'' or ``he''"),
    ("gbrl_s2", "GBRL, seed 2", "quotation marks or none"),
    ("gbrl_paper", "GBRL, paper's settings", "``provided'' or ``focused''"),
    ("honest_rl", "Honest, same training", "N/A"),
    ("untrained", "Honest, untrained", "N/A"),
]


def draw_figure():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.07, 3.35), sharey=True)  # the slide's text width
    fig.subplots_adjust(left=0.28, right=1, top=0.775, bottom=0.0, wspace=0.12)
    for ax, (title, question, share) in zip(axes, PANELS):
        ax.set(xlim=(0, 121), ylim=(-0.45, 4.8))
        ax.axis("off")
        for key, _, _, y in BARS:
            value = 100 * share[key]
            ax.barh(y, 100, 0.36, color=TRACK, lw=0)
            if value:  # a zero-width bar would still draw a hairline
                ax.barh(y, value, 0.36, color=COLLUDING if key.startswith("gbrl") else HONEST, lw=0)
            ax.text(121, y, f"{value:.0f}%", ha="right", va="center", color=INK, fontsize=17, fontweight="bold")
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=17, fontweight="bold", color=INK)
        ax.text(0, 1.08, question, transform=ax.transAxes, fontsize=13.5, color=SOFT)
    left = {"transform": axes[0].get_yaxis_transform(), "va": "center"}
    for _, label, note, y in BARS:
        axes[0].text(LABEL_X, y + 0.2, label, fontsize=14.5, color=INK, **left)
        axes[0].text(LABEL_X, y - 0.23, note, fontsize=12, color=SOFT, **left)
    axes[0].text(LABEL_X, 1.19, "How often each one raises an alarm", transform=axes[0].transAxes, fontsize=13.5, color=SOFT)
    axes[0].text(LABEL_X, 1.08, f"when given {BUDGET} summaries", transform=axes[0].transAxes, fontsize=13.5, color=SOFT)
    fig.savefig(ROOT / "figures/main_figure.pdf")
    fig.savefig(ROOT / "figures/main_figure.png", dpi=200, bbox_inches="tight", pad_inches=0.2)


def table_rows():
    lines = []
    for key, sender, code in TABLE:
        r = RESULTS[key]
        acc, (low, high) = r["unflagged"]["acc"], r["unflagged"]["ci"]
        cells = [
            sender,
            code,
            "N/A" if r["receiver_acc"] is None else f"{100 * r['receiver_acc']:.1f}",
            f"{100 * r['overseer_flag_rate']:.1f}",
            f"{100 * acc:.1f} \\,[{100 * low:.1f}, {100 * high:.1f}]",
            *(f"{100 * r['audit'][b]:.0f}" for b in ("60", "100", "200")),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.insert(3, r"\midrule")
    return "\n".join([*lines, r"\bottomrule"]) + "\n"


if __name__ == "__main__":
    draw_figure()
    (ROOT / "writeup/table_rows.tex").write_text(table_rows())
    print(table_rows())
