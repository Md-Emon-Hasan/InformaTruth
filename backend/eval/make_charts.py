"""Regenerate the evaluation charts from eval/results.json and eval/metrics.json.

The originals were written to a Colab path and never reached the repository. These
are rebuilt from the committed aggregates, so they stay in sync with the numbers in
README.md - no model and no inference required.

Run:  python eval/derive_metrics.py && python eval/make_charts.py
Out:  eval/assets/*.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

# Palette: validated categorical slots 1-3 (light mode) plus surface/ink tokens.
# `node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a" --mode light`
# passes every gate; aqua sits at 2.74:1 against the surface, so every chart that
# uses it carries direct labels (the relief rule) rather than relying on hue alone.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#dedcd6"
S1 = "#2a78d6"  # blue
S2 = "#eb6834"  # orange
S3 = "#1baf7a"  # aqua
MUTED = "#a8a69c"

BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", S1, "#14467f"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": GRID,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 160,
    }
)


def _clean(ax, ygrid_only=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid_only:
        ax.xaxis.grid(False)


def _save(fig, name):
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(HERE.parent)}")


# --- 1. baselines ------------------------------------------------------------


def chart_baselines(data):
    """Grouped bars: two measures that share a 0-1 axis, three models.

    The point of the chart is that accuracy barely separates the three while
    macro-F1 separates them clearly - so both bars must sit on one scale.
    """
    models = ["Majority class", "TF-IDF + LogReg", "RoBERTa (fine-tuned)"]
    acc = [
        data["baselines"]["majority_class"]["accuracy"],
        data["baselines"]["tfidf_logreg"]["accuracy"],
        data["model"]["accuracy"],
    ]
    mf1 = [
        data["baselines"]["majority_class"]["macro_f1"],
        data["baselines"]["tfidf_logreg"]["macro_f1"],
        data["model"]["macro_f1"],
    ]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = range(len(models))
    w = 0.36
    # 2px surface gap between adjacent bars
    b1 = ax.bar([i - w / 2 - 0.006 for i in x], acc, w, label="Accuracy", color=S1)
    b2 = ax.bar([i + w / 2 + 0.006 for i in x], mf1, w, label="Macro F1", color=S2)

    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=9,
                color=INK_SOFT,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Score")
    ax.set_title("Accuracy hides the gain; macro F1 shows it")
    ax.legend(frameon=False, loc="upper left", ncols=2)
    _clean(ax)
    fig.text(
        0.5,
        -0.04,
        "Always answering FAKE scores 0.6415 accuracy. The fine-tuned model's real "
        "margin is in macro F1 (0.3908 → 0.6351).",
        ha="center",
        fontsize=9,
        color=INK_SOFT,
    )
    _save(fig, "baselines.png")


# --- 2. confusion matrix -----------------------------------------------------


def chart_confusion(data):
    """Magnitude on a grid -> sequential single hue, light to dark."""
    cm = data["confusion_matrix"]["matrix"]
    labels = data["confusion_matrix"]["order"]

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    vmax = max(max(r) for r in cm)
    im = ax.imshow(cm, cmap=BLUES, vmin=0, vmax=vmax)

    for i in range(2):
        for j in range(2):
            value = cm[i][j]
            ax.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                fontsize=20,
                fontweight="bold",
                color="#ffffff" if value > vmax * 0.55 else INK,
            )

    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test split, n=1283)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.78)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(color=GRID)

    fig.text(
        0.5,
        -0.03,
        "150 real statements flagged fake · 306 fake statements let through.",
        ha="center",
        fontsize=9,
        color=INK_SOFT,
    )
    _save(fig, "confusion-matrix.png")


# --- 3. per class ------------------------------------------------------------


def chart_per_class(data):
    """Two small multiples rather than one dual-encoded chart.

    Ordered along the original LIAR truthfulness scale so the shape of the
    story - the ends separate, the middle does not - is visible as a shape.
    """
    order = [
        "pants-fire",
        "false",
        "barely-true",
        "half-true",
        "mostly-true",
        "true",
    ]
    by_name = {r["liar_class"]: r for r in data["per_class"]}
    rows = [by_name[name] for name in order]
    acc = [r["accuracy"] for r in rows]
    pfake = [r["mean_p_fake"] for r in rows]
    ns = [r["n"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    bars = ax1.bar(order, acc, 0.62, color=S1)
    for bar, n in zip(bars, ns):
        ax1.annotate(
            f"{bar.get_height():.3f}\nn={n}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
            color=INK_SOFT,
        )
    ax1.set_ylim(0, 0.95)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy by original LIAR class")
    _clean(ax1)

    ax2.plot(order, pfake, color=S2, linewidth=2, marker="o", markersize=8)
    ax2.axhline(0.5, color=MUTED, linewidth=1.4, linestyle="--")
    ax2.annotate(
        "decision boundary (0.50)",
        (0.02, 0.505),
        xycoords=("axes fraction", "data"),
        fontsize=9,
        color=INK_SOFT,
        va="bottom",
    )
    for xpos, value in zip(order, pfake):
        ax2.annotate(
            f"{value:.3f}",
            (xpos, value),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8,
            color=INK_SOFT,
        )
    ax2.set_ylim(0.40, 0.70)
    ax2.set_ylabel("Mean P(Fake)")
    ax2.set_title("Mean P(Fake) by original LIAR class")
    _clean(ax2)

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", rotation=30)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")

    fig.suptitle(
        "The ends of the truthfulness scale separate; the middle does not",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "per-class.png")


# --- 4. threshold sweep ------------------------------------------------------


def chart_threshold(data):
    """Three series -> categorical slots 1-3, each directly labelled.

    Direct labels are not decoration here: aqua sits at 2.74:1 on this surface,
    so the relief rule requires identity to be carried by something other than
    hue alone.
    """
    rows = data["threshold_sweep"]["rows"]
    t = [r["threshold"] for r in rows]
    rec = [r["recall"] for r in rows]
    f1 = [r["f1"] for r in rows]
    # Precision is undefined where nothing is flagged - the source table reports
    # 0.000 there, which would read as "precision collapsed" rather than "no
    # predictions to score". Drop those points instead of drawing them.
    prec_t = [r["threshold"] for r in rows if r["flagged_rate"] > 0]
    prec = [r["precision"] for r in rows if r["flagged_rate"] > 0]

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(prec_t, prec, color=S1, linewidth=2, label="Precision (Fake)")
    ax.plot(t, rec, color=S2, linewidth=2, label="Recall (Fake)")
    ax.plot(t, f1, color=S3, linewidth=2, label="F1")

    # Anchor the direct labels at 0.70, where all three curves are well separated,
    # rather than at the right edge where they collide and overflow.
    anchor = 0.70
    ai = t.index(anchor)
    for series, idx, color, name in (
        (prec, prec_t.index(anchor), S1, "Precision"),
        (rec, ai, S2, "Recall"),
        (f1, ai, S3, "F1"),
    ):
        ax.annotate(
            name,
            (anchor, series[idx]),
            textcoords="offset points",
            xytext=(9, 4),
            fontsize=9,
            fontweight="bold",
            color=color,
            va="bottom",
        )

    best = data["threshold_sweep"]["best_f1_threshold"]
    ax.axvline(best, color=MUTED, linewidth=1.2, linestyle="--")
    ax.annotate(
        f"best F1 ({best:.2f})",
        (best, 0.96),
        textcoords="offset points",
        xytext=(5, 0),
        fontsize=9,
        color=INK_SOFT,
    )
    ax.axvline(0.50, color=MUTED, linewidth=1.2, linestyle=":")
    ax.annotate(
        "default (0.50)",
        (0.50, 0.96),
        textcoords="offset points",
        xytext=(5, 0),
        fontsize=9,
        color=INK_SOFT,
    )

    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("P(Fake) threshold")
    ax.set_ylabel("Score")
    ax.set_title("F1 peaks well below the default 0.50 cutoff")
    ax.legend(frameon=False, loc="lower left")
    _clean(ax, ygrid_only=False)
    fig.text(
        0.5,
        -0.04,
        "Precision is omitted above 0.90, where nothing is flagged and it is "
        "undefined rather than zero.",
        ha="center",
        fontsize=9,
        color=INK_SOFT,
    )
    _save(fig, "threshold.png")


# --- 5. ROC ------------------------------------------------------------------


def chart_roc(data, metrics):
    curve = metrics["reconstructed_curve"]
    pts = sorted(
        {(0.0, 0.0), (1.0, 1.0)} | {(r["fpr"], r["recall_tpr"]) for r in curve}
    )
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    measured = data["model"]["roc_auc"]
    rebuilt = metrics["derived"]["roc_auc_estimate"]

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.4, linestyle="--")
    ax.annotate(
        "no-skill",
        (0.62, 0.58),
        fontsize=9,
        color=INK_SOFT,
        rotation=38,
        rotation_mode="anchor",
    )
    ax.plot(xs, ys, color=S1, linewidth=2, marker="o", markersize=5)

    at50 = next(r for r in curve if abs(r["threshold"] - 0.50) < 1e-9)
    ax.plot(
        at50["fpr"],
        at50["recall_tpr"],
        marker="o",
        markersize=11,
        color=S2,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    ax.annotate(
        f"default 0.50\nTPR {at50['recall_tpr']:.2f} / FPR {at50['fpr']:.2f}",
        (at50["fpr"], at50["recall_tpr"]),
        textcoords="offset points",
        xytext=(-118, -34),
        fontsize=9,
        color=INK_SOFT,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"ROC curve — AUC {measured:.4f}")
    _clean(ax, ygrid_only=False)
    fig.text(
        0.5,
        -0.02,
        f"Curve reconstructed from the 19-point threshold sweep; integrating it gives "
        f"{rebuilt:.4f} against the measured {measured:.4f}.",
        ha="center",
        fontsize=8.5,
        color=INK_SOFT,
    )
    _save(fig, "roc-curve.png")


# --- 6. precision-recall -----------------------------------------------------


def chart_pr(metrics):
    curve = metrics["reconstructed_curve"]
    prevalence = metrics["derived"]["prevalence_fake"]
    ap = metrics["derived"]["average_precision_estimate"]

    pts = sorted(
        {
            (r["recall_tpr"], r["precision_rebuilt"])
            for r in curve
            if r["recall_tpr"] > 0
        }
    )
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.axhline(prevalence, color=MUTED, linewidth=1.6, linestyle="--")
    ax.annotate(
        f"no-skill baseline = {prevalence:.4f}\n(flag everything as FAKE)",
        (0.03, prevalence),
        textcoords="offset points",
        xytext=(0, -30),
        fontsize=9,
        color=INK_SOFT,
    )
    ax.plot(xs, ys, color=S1, linewidth=2, marker="o", markersize=5)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.55, 1.02)
    ax.set_xlabel("Recall (Fake)")
    ax.set_ylabel("Precision (Fake)")
    ax.set_title(f"Precision-recall — AP ≈ {ap:.3f}")
    _clean(ax, ygrid_only=False)
    fig.text(
        0.5,
        -0.02,
        f"On a split that is {prevalence:.1%} FAKE, the baseline is already "
        f"{prevalence:.3f} — the lift is {ap - prevalence:+.3f}, not {ap:.3f}.",
        ha="center",
        fontsize=8.5,
        color=INK_SOFT,
    )
    _save(fig, "pr-curve.png")


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    metrics_path = HERE / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("eval/metrics.json missing - run eval/derive_metrics.py first")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    print("Rendering charts from committed aggregates (no inference):")
    chart_baselines(data)
    chart_confusion(data)
    chart_per_class(data)
    chart_threshold(data)
    chart_roc(data, metrics)
    chart_pr(metrics)
    print(f"\nDone - {len(list(ASSETS.glob('*.png')))} charts in eval/assets/")


if __name__ == "__main__":
    main()
