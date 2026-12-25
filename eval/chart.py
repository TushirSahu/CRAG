import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"plain": "Plain RAG", "crag": "CRAG", "crag_trust": "CRAG + trust check"}
GROUPS = {
    "answerable": "The answer is in the documents",
    "unanswerable": "The answer is not in the documents",
}
OUTCOMES = {
    "correct": ("Correct", "#257de0", "white"),
    "abstained": ("Says it doesn't know", "#d6d6d6", "#191919"),
    "wrong": ("Wrong", "#f47230", "#191919"),
    "error": ("Failed", "#666666", "white"),
}


def draw(summary: dict, path: Path) -> None:
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, facecolor="white")
    used = [
        key
        for key in OUTCOMES
        if any(system[g][key] for system in summary.values() for g in GROUPS)
    ]
    for ax, (group, title) in zip(axes, GROUPS.items(), strict=True):
        for row, system in enumerate(summary.values()):
            left = 0
            for key in used:
                count = system[group][key]
                if not count:
                    continue
                _, color, ink = OUTCOMES[key]
                ax.barh(row, count, 0.5, left, color=color, edgecolor="white", linewidth=2)
                if count / system[group]["n"] >= 0.06:
                    ax.text(left + count / 2, row, count, color=ink, ha="center", va="center")
                left += count
        n = next(iter(summary.values()))[group]["n"]
        ax.set_title(f"{title} ({n} questions)", loc="left", fontsize=11, color="#191919")
        ax.set_xlim(0, n)
        ax.set_xticks([])
        ax.set_yticks(range(len(summary)), [NAMES[name] for name in summary], color="#191919")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=OUTCOMES[key][1]) for key in used]
    fig.legend(
        handles,
        [OUTCOMES[key][0] for key in used],
        loc="lower center",
        ncols=len(used),
        frameon=False,
        labelcolor="#191919",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    results = Path(__file__).parent / "results"
    draw(json.loads((results / "test.json").read_text())["summary"], results / "chart.png")
