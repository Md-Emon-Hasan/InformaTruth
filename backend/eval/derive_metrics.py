"""Derive industry-standard classification metrics from the aggregates in
results.json - without re-running the model.

Why this exists: the per-sample predictions (p_fake, y_pred) from the fine-tuning
run were never persisted, and inference is not available here. But a 2x2 confusion
matrix and a threshold sweep carry more information than they look like they do:

  * Every confusion-matrix metric (MCC, Cohen's kappa, specificity, NPV, Youden's J)
    is an exact function of the four cells. Nothing is approximated.

  * Each threshold-sweep row reports recall and flagged_rate. With P and N known,
    that pins down TP and FP exactly at that threshold:
        TP = recall * P
        FP = flagged_rate * (P + N) - TP
    which yields an exact (FPR, TPR) and (recall, precision) point per threshold -
    i.e. a 19-point ROC curve and PR curve.

The only approximation is integrating those curves: 19 points is a coarse grid, so
ROC-AUC/PR-AUC computed here are estimates. Everything else is exact.

Three self-checks guard the reconstruction, and the script exits non-zero if any
fails:
  1. precision rebuilt from (recall, flagged_rate) must match the reported precision
  2. FPR rebuilt at threshold 0.50 must match the confusion matrix's 150/460
  3. ROC-AUC integrated over the rebuilt curve must land near the notebook's exact value

Run:  python eval/derive_metrics.py
Out:  eval/metrics.json, eval/metrics.md
"""

import csv
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "predictions.csv"

# Slices smaller than this are reported but not interpreted - a macro-F1 over
# 20 statements is noise wearing a decimal point.
MIN_SLICE_N = 50
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 42

# Tolerances for the self-checks. The first two are exact reconstructions limited
# only by the 3-decimal rounding in the source table; the third integrates a
# 19-point curve against a value computed over all 1283 points, so it is looser.
TOL_PRECISION = 0.005
TOL_FPR = 0.010
TOL_ROC_AUC = 0.020


# --- exact: confusion matrix -------------------------------------------------


def confusion_metrics(tn, fp, fn, tp):
    """Every value here is an exact function of the four cells."""
    total = tn + fp + fn + tp
    p = tp + fn  # actual FAKE
    n = tn + fp  # actual REAL

    recall = tp / p  # sensitivity / TPR
    specificity = tn / n  # TNR
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0

    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den else 0.0

    observed = (tp + tn) / total
    expected = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / total**2
    kappa = (observed - expected) / (1 - expected) if expected != 1 else 0.0

    return {
        "mcc": mcc,
        "cohens_kappa": kappa,
        "balanced_accuracy": (recall + specificity) / 2,
        "sensitivity_recall_fake": recall,
        "specificity_tnr": specificity,
        "false_positive_rate": fp / n,
        "false_negative_rate": fn / p,
        "precision_fake": precision,
        "negative_predictive_value": npv,
        "youdens_j": recall + specificity - 1,
        "prevalence_fake": p / total,
    }


# --- exact per point: rebuild ROC / PR from the threshold sweep ---------------


def rebuild_curves(rows, p, n):
    """Recover (TP, FP) at each swept threshold, then the ROC and PR points.

    Returns the per-threshold table plus the largest disagreement between the
    precision we rebuild and the precision the notebook reported - that gap is
    the honest measure of how well this reconstruction works.
    """
    total = p + n
    table = []
    worst_precision_gap = 0.0

    for row in rows:
        recall = row["recall"]
        tp = recall * p
        flagged = row["flagged_rate"] * total
        fp = max(flagged - tp, 0.0)  # clamp: inputs are rounded to 3 decimals

        precision_rebuilt = tp / (tp + fp) if (tp + fp) else 0.0
        if row["recall"] > 0:  # precision is undefined/meaningless at zero recall
            worst_precision_gap = max(
                worst_precision_gap, abs(precision_rebuilt - row["precision"])
            )

        table.append(
            {
                "threshold": row["threshold"],
                "tp": round(tp, 1),
                "fp": round(fp, 1),
                "recall_tpr": recall,
                "fpr": fp / n,
                "precision_reported": row["precision"],
                "precision_rebuilt": precision_rebuilt,
                "f1": row["f1"],
                "flagged_rate": row["flagged_rate"],
            }
        )

    return table, worst_precision_gap


def roc_auc_trapezoid(table):
    """Integrate the rebuilt ROC curve. Anchored at (0,0) and (1,1)."""
    pts = {(0.0, 0.0), (1.0, 1.0)}
    for r in table:
        pts.add((r["fpr"], r["recall_tpr"]))
    pts = sorted(pts)
    return sum(
        (pts[i + 1][0] - pts[i][0]) * (pts[i + 1][1] + pts[i][1]) / 2
        for i in range(len(pts) - 1)
    )


def average_precision(table, prevalence):
    """Step-interpolated AP, the same summation sklearn's average_precision_score
    uses. Anchored at recall 0 (precision 1) and recall 1 (precision = prevalence,
    which is what a classifier that flags everything achieves)."""
    pts = {(0.0, 1.0), (1.0, prevalence)}
    for r in table:
        if r["recall_tpr"] > 0:
            pts.add((r["recall_tpr"], r["precision_rebuilt"]))
    pts = sorted(pts)
    return sum((pts[i + 1][0] - pts[i][0]) * pts[i + 1][1] for i in range(len(pts) - 1))


def operating_points(table, targets=(0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50)):
    """For each recall target, the swept threshold that reaches it with the
    lowest false-positive rate. This is how moderation systems are specified:
    'catch 90% of the fakes' is a policy choice, and FPR is its price."""
    out = []
    for target in targets:
        feasible = [r for r in table if r["recall_tpr"] >= target]
        if not feasible:
            out.append({"recall_target": target, "achievable": False})
            continue
        best = min(feasible, key=lambda r: r["fpr"])
        out.append(
            {
                "recall_target": target,
                "achievable": True,
                "threshold": best["threshold"],
                "recall_achieved": best["recall_tpr"],
                "fpr": best["fpr"],
                "precision": best["precision_rebuilt"],
                "flagged_rate": best["flagged_rate"],
            }
        )
    return out


# --- optional: exact metrics, only if per-sample predictions exist -----------
#
# Everything above works from aggregates. These need one probability per row,
# which only eval/regenerate_predictions.py can produce. When predictions.csv is
# absent the whole section is skipped and the report says so.


def load_predictions():
    if not PREDICTIONS.exists():
        return None
    rows = []
    with PREDICTIONS.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "y_true": int(r["y_true"]),
                    "y_pred": int(r["y_pred"]),
                    "p_fake": float(r["p_fake"]),
                    "liar_class": r.get("liar_class", ""),
                    "subject": r.get("subject", ""),
                    "speaker": r.get("speaker", ""),
                    "party_affiliation": r.get("party_affiliation", ""),
                }
            )
    return rows or None


def macro_f1(pairs):
    """Unweighted mean of the two per-class F1 scores."""
    scores = []
    for cls in (0, 1):
        tp = sum(1 for yt, yp in pairs if yp == cls and yt == cls)
        fp = sum(1 for yt, yp in pairs if yp == cls and yt != cls)
        fn = sum(1 for yt, yp in pairs if yp != cls and yt == cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
    return sum(scores) / len(scores)


def exact_roc_auc(rows):
    """Rank-based (Mann-Whitney U), with averaged ranks for tied scores."""
    ordered = sorted(rows, key=lambda r: r["p_fake"])
    ranks = [0.0] * len(ordered)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1]["p_fake"] == ordered[i]["p_fake"]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = average_rank
        i = j + 1

    pos = sum(1 for r in ordered if r["y_true"] == 1)
    neg = len(ordered) - pos
    if not pos or not neg:
        return None
    rank_sum = sum(rank for rank, r in zip(ranks, ordered) if r["y_true"] == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def exact_average_precision(rows):
    ordered = sorted(rows, key=lambda r: -r["p_fake"])
    total_pos = sum(1 for r in ordered if r["y_true"] == 1)
    if not total_pos:
        return None
    tp = 0
    ap = 0.0
    for i, r in enumerate(ordered, start=1):
        if r["y_true"] == 1:
            tp += 1
            ap += tp / i  # precision at this recall step
    return ap / total_pos


def brier_score(rows):
    return sum((r["p_fake"] - r["y_true"]) ** 2 for r in rows) / len(rows)


def bootstrap_macro_f1(rows, rounds=BOOTSTRAP_ROUNDS, seed=BOOTSTRAP_SEED):
    rng = random.Random(seed)
    n = len(rows)
    samples = []
    for _ in range(rounds):
        drawn = [rows[rng.randrange(n)] for _ in range(n)]
        samples.append(macro_f1([(r["y_true"], r["y_pred"]) for r in drawn]))
    samples.sort()
    return {
        "point_estimate": macro_f1([(r["y_true"], r["y_pred"]) for r in rows]),
        "ci_lower_95": samples[int(0.025 * rounds)],
        "ci_upper_95": samples[int(0.975 * rounds) - 1],
        "rounds": rounds,
        "seed": seed,
    }


def slice_metrics(rows, column, top_n=8, multi_label=False):
    """Macro-F1 per group. Fairness work starts here: a headline number can hide
    a group the model is much worse on.

    `multi_label` splits comma-separated values, which LIAR's `subject` field
    uses ("military,veterans,voting-record"). Grouping on the raw string instead
    would make almost every combination unique and every slice too small to read.
    A statement then counts once under each of its subjects, so the group sizes
    sum to more than the split.
    """
    groups = {}
    for r in rows:
        raw = (r.get(column) or "").strip()
        if multi_label:
            keys = [k.strip() for k in raw.split(",") if k.strip()] or ["(unspecified)"]
        else:
            keys = [raw or "(unspecified)"]
        for key in keys:
            groups.setdefault(key, []).append(r)

    out = []
    for key, members in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:top_n]:
        pairs = [(m["y_true"], m["y_pred"]) for m in members]
        out.append(
            {
                "slice": key,
                "n": len(members),
                "macro_f1": macro_f1(pairs),
                "accuracy": sum(1 for yt, yp in pairs if yt == yp) / len(pairs),
                "fake_share": sum(1 for yt, _ in pairs if yt == 1) / len(pairs),
                "interpretable": len(members) >= MIN_SLICE_N,
            }
        )
    return out


def equivalent_threshold(rows, target_flagged_rate, step=0.0005):
    """The cutoff at which these predictions flag the same share of rows that
    the measured run flagged at 0.50.

    If that cutoff is not 0.50, the two runs rank statements the same way but
    sit on different probability scales - so their threshold-dependent numbers
    are not comparable even though their ROC AUC is.
    """
    probs = [r["p_fake"] for r in rows]
    total = len(probs)
    best = None
    t = min(probs)
    while t <= max(probs):
        flagged = sum(1 for p in probs if p >= t) / total
        gap = abs(flagged - target_flagged_rate)
        if best is None or gap < best[0]:
            best = (gap, t, flagged)
        t += step
    return {"threshold": round(best[1], 4), "flagged_rate": round(best[2], 4)}


def reconcile(data, rows, exact):
    """Do predictions.csv and results.json describe the same run?

    results.json is a record of the original fine-tuning run. predictions.csv
    comes from whatever weights are committed now. Quoting numbers from both as
    though they describe one model is the specific mistake this guards against.
    """
    measured = data["model"]
    cm = data["confusion_matrix"]
    published_flagged = (cm["fp"] + cm["tp"]) / sum(
        [cm["tn"], cm["fp"], cm["fn"], cm["tp"]]
    )

    deltas = {
        "accuracy": exact["accuracy"] - measured["accuracy"],
        "macro_f1": exact["macro_f1"] - measured["macro_f1"],
        "roc_auc": exact["roc_auc_exact"] - measured["roc_auc"],
    }
    equivalent = equivalent_threshold(rows, published_flagged)

    # ROC AUC is threshold-free: if it agrees while the others do not, the
    # ranking survived and only the probability scale moved.
    same_ranking = abs(deltas["roc_auc"]) <= 0.02
    same_operating_point = (
        abs(deltas["accuracy"]) <= 0.005 and abs(deltas["macro_f1"]) <= 0.005
    )

    if same_ranking and same_operating_point:
        verdict = "same run"
    elif same_ranking:
        verdict = "same ranking, different probability scale"
    else:
        verdict = "different run"

    return {
        "verdict": verdict,
        "deltas": {k: round(v, 4) for k, v in deltas.items()},
        "published_flagged_rate_at_0.50": round(published_flagged, 4),
        "equivalent_threshold": equivalent,
        "threshold_dependent_numbers_comparable": same_operating_point,
    }


def per_sample_metrics(rows):
    return {
        "n": len(rows),
        "accuracy": sum(1 for r in rows if r["y_true"] == r["y_pred"]) / len(rows),
        "macro_f1": macro_f1([(r["y_true"], r["y_pred"]) for r in rows]),
        "roc_auc_exact": exact_roc_auc(rows),
        "average_precision_exact": exact_average_precision(rows),
        "brier_score": brier_score(rows),
        "macro_f1_bootstrap": bootstrap_macro_f1(rows),
        "slices": {
            "party_affiliation": slice_metrics(rows, "party_affiliation"),
            "subject": slice_metrics(rows, "subject", multi_label=True),
        },
    }


# --- reporting ---------------------------------------------------------------


def build_reconciliation_section(rec, data, exact):
    lines = []
    a = lines.append
    a("## Do the committed weights match the published numbers?")
    a("")

    measured = data["model"]
    a("| | predictions.csv | results.json | Delta |")
    a("|---|---|---|---|")
    a(
        f"| Accuracy | {exact['accuracy']:.4f} | {measured['accuracy']:.4f} | "
        f"{rec['deltas']['accuracy']:+.4f} |"
    )
    a(
        f"| Macro F1 | {exact['macro_f1']:.4f} | {measured['macro_f1']:.4f} | "
        f"{rec['deltas']['macro_f1']:+.4f} |"
    )
    a(
        f"| ROC AUC | {exact['roc_auc_exact']:.4f} | {measured['roc_auc']:.4f} | "
        f"{rec['deltas']['roc_auc']:+.4f} |"
    )
    a("")
    a(f"**Verdict: {rec['verdict']}.**")
    a("")

    if rec["verdict"] == "same run":
        a(
            "The committed weights reproduce the published numbers, so every figure "
            "in this report describes one model."
        )
    elif rec["verdict"] == "same ranking, different probability scale":
        eq = rec["equivalent_threshold"]
        a(
            f"ROC AUC agrees, so the committed weights rank statements the same way "
            f"the measured run did. The probability scale is what moved: the measured "
            f"run flagged {rec['published_flagged_rate_at_0.50']:.1%} of the test "
            f"split at a 0.50 cutoff, and these predictions reach that same share "
            f"only at **{eq['threshold']:.2f}**."
        )
        a("")
        a(
            "That makes the two sets of numbers comparable in one direction only. "
            "ROC AUC, and anything else computed over the ranking, carries across. "
            "Accuracy, macro-F1, precision, recall, the confusion matrix and the "
            "threshold sweep do not - those describe the measured run at its own "
            "cutoff, not the committed weights at theirs."
        )
    else:
        a(
            "ROC AUC does not agree either, so these are different models. The "
            "numbers in results.json do not describe the committed weights at all "
            "and should be regenerated from this run."
        )
    a("")
    return lines


def build_per_sample_section(exact):
    lines = []
    a = lines.append
    a("## Metrics that need per-sample predictions")
    a("")

    if exact is None:
        a(
            "**Not available.** These require one probability per test row, and the "
            "fine-tuning run never persisted them. Run `python "
            "eval/regenerate_predictions.py` on a machine with the model weights and "
            "re-run this script - the section fills in automatically:"
        )
        a("")
        a("| Metric | Why it needs per-sample data |")
        a("|---|---|")
        a("| Brier score | Squared error of each probability against its label |")
        a(
            "| Exact average precision | The 19-point estimate above interpolates a "
            "curve; the exact value walks every row |"
        )
        a(
            "| Per-slice macro-F1 (party, subject) | Each statement's prediction has "
            "to be joined back to its LIAR metadata |"
        )
        a("| Bootstrap confidence intervals | Resampling needs the individual rows |")
        a("")
        return lines

    b = exact["macro_f1_bootstrap"]
    a("Computed from `predictions.csv` - exact, not interpolated.")
    a("")
    a("| Metric | Value |")
    a("|---|---|")
    a(f"| n | {exact['n']} |")
    a(f"| Accuracy | {exact['accuracy']:.4f} |")
    a(f"| Macro F1 | {exact['macro_f1']:.4f} |")
    a(f"| ROC AUC (exact) | {exact['roc_auc_exact']:.4f} |")
    a(f"| Average precision (exact) | {exact['average_precision_exact']:.4f} |")
    a(f"| **Brier score** | **{exact['brier_score']:.4f}** |")
    a(
        f"| Macro F1, 95% CI | {b['ci_lower_95']:.4f} - {b['ci_upper_95']:.4f} "
        f"({b['rounds']} bootstrap rounds) |"
    )
    a("")

    for column, title in (
        ("party_affiliation", "By party affiliation"),
        ("subject", "By subject"),
    ):
        a(f"### {title}")
        a("")
        a("| Slice | n | Macro F1 | Accuracy | Share FAKE | |")
        a("|---|---|---|---|---|---|")
        for s in exact["slices"][column]:
            note = "" if s["interpretable"] else f"n < {MIN_SLICE_N}, not interpreted"
            a(
                f"| {s['slice']} | {s['n']} | {s['macro_f1']:.4f} | "
                f"{s['accuracy']:.4f} | {s['fake_share']:.1%} | {note} |"
            )
        a("")

    return lines


def build_markdown(data, derived, table, ops, checks, exact, rec):
    cm = data["confusion_matrix"]
    model = data["model"]
    base = data["baselines"]
    d = derived
    lines = []
    a = lines.append

    a("<!-- Generated by eval/derive_metrics.py - do not edit by hand. -->")
    a("")
    a("# Derived metrics")
    a("")
    a(
        "Everything below is computed from `results.json` alone. No model is loaded "
        "and no inference is run."
    )
    a("")

    if rec is not None:
        lines.extend(build_reconciliation_section(rec, data, exact))

    a("## Threshold-independent summary")
    a("")
    a("| Metric | Value | Source |")
    a("|---|---|---|")
    a(f"| Accuracy | {model['accuracy']:.4f} | measured |")
    a(f"| Macro F1 | {model['macro_f1']:.4f} | measured |")
    a(f"| ROC AUC | {model['roc_auc']:.4f} | measured |")
    a(f"| **MCC** | **{d['mcc']:.4f}** | derived (exact) |")
    a(f"| **Cohen's kappa** | **{d['cohens_kappa']:.4f}** | derived (exact) |")
    a(f"| Balanced accuracy | {d['balanced_accuracy']:.4f} | derived (exact) |")
    a(f"| Youden's J | {d['youdens_j']:.4f} | derived (exact) |")
    a(
        f"| PR AUC (Average Precision) | ~{d['average_precision_estimate']:.3f} "
        f"| derived (estimate) |"
    )
    a(
        f"| PR AUC of a no-skill classifier | {d['prevalence_fake']:.4f} "
        f"| derived (exact) |"
    )
    a("")
    a(
        f"MCC {d['mcc']:.2f} and kappa {d['cohens_kappa']:.2f} tell the same story "
        f"the majority-class baseline does: both are near zero for a coin-flip and "
        f"1.0 for a perfect classifier, so ~0.28-0.29 is a real but modest signal. "
        f"They are the honest headline for an imbalanced binary task."
    )
    a("")
    a(
        f"The PR AUC needs its baseline to mean anything: FAKE is "
        f"{d['prevalence_fake']:.1%} of the test split, so a classifier that flags "
        f"everything already scores {d['prevalence_fake']:.3f}. The lift over that is "
        f"~{d['average_precision_estimate'] - d['prevalence_fake']:+.3f}, not the "
        f"{d['average_precision_estimate']:.3f} headline."
    )
    a("")

    a("## At the default 0.50 cutoff")
    a("")
    a("| Metric | Value |")
    a("|---|---|")
    a(f"| Precision (Fake) | {d['precision_fake']:.4f} |")
    a(f"| Recall / Sensitivity (Fake) | {d['sensitivity_recall_fake']:.4f} |")
    a(f"| Specificity (Real) | {d['specificity_tnr']:.4f} |")
    a(f"| **False positive rate** | **{d['false_positive_rate']:.4f}** |")
    a(f"| False negative rate | {d['false_negative_rate']:.4f} |")
    a(f"| Negative predictive value | {d['negative_predictive_value']:.4f} |")
    a("")
    a(
        f"Confusion matrix (rows true, cols predicted): "
        f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}."
    )
    a("")

    a("## Operating points: what each recall target costs")
    a("")
    a(
        "Content-moderation systems are specified by the recall they must hit; the "
        "false-positive rate is the price. Read this table as 'to catch X% of fakes, "
        "we wrongly flag Y% of real statements'."
    )
    a("")
    a("| Recall target | Threshold | Recall | **FPR** | Precision | Share flagged |")
    a("|---|---|---|---|---|---|")
    for o in ops:
        if not o["achievable"]:
            a(f"| {o['recall_target']:.0%} | — | not reachable | — | — | — |")
            continue
        a(
            f"| {o['recall_target']:.0%} | {o['threshold']:.2f} | "
            f"{o['recall_achieved']:.3f} | **{o['fpr']:.3f}** | "
            f"{o['precision']:.3f} | {o['flagged_rate']:.1%} |"
        )
    a("")
    a(
        f"At 90% recall the model flags {ops[1]['fpr']:.0%} of real statements as fake "
        f"- the operating point exists, but it is not cheap. This is the number a "
        f"deployment conversation turns on, and accuracy never shows it."
    )
    a("")

    a("## Reconstructed ROC / PR curve")
    a("")
    a("| Threshold | TP | FP | TPR (recall) | FPR | Precision | F1 |")
    a("|---|---|---|---|---|---|---|")
    for r in table:
        a(
            f"| {r['threshold']:.2f} | {r['tp']:.0f} | {r['fp']:.0f} | "
            f"{r['recall_tpr']:.3f} | {r['fpr']:.3f} | "
            f"{r['precision_rebuilt']:.3f} | {r['f1']:.3f} |"
        )
    a("")

    a("## Self-checks")
    a("")
    a(
        "The reconstruction is only trustworthy if it reproduces values that were "
        "measured independently. All three must pass or the script exits non-zero."
    )
    a("")
    a("| Check | Rebuilt | Reference | Delta | Tolerance | |")
    a("|---|---|---|---|---|---|")
    for c in checks:
        mark = "pass" if c["passed"] else "**FAIL**"
        a(
            f"| {c['name']} | {c['rebuilt']:.4f} | {c['reference']:.4f} | "
            f"{c['delta']:.4f} | {c['tolerance']:.3f} | {mark} |"
        )
    a("")

    a("## Baselines")
    a("")
    a("| | Accuracy | Macro F1 | ROC AUC |")
    a("|---|---|---|---|")
    a(
        f"| Majority class | {base['majority_class']['accuracy']:.4f} | "
        f"{base['majority_class']['macro_f1']:.4f} | — |"
    )
    a(
        f"| TF-IDF + LogReg | {base['tfidf_logreg']['accuracy']:.4f} | "
        f"{base['tfidf_logreg']['macro_f1']:.4f} | "
        f"{base['tfidf_logreg']['roc_auc']:.4f} |"
    )
    a(
        f"| **RoBERTa** | **{model['accuracy']:.4f}** | **{model['macro_f1']:.4f}** | "
        f"**{model['roc_auc']:.4f}** |"
    )
    a("")

    lines.extend(build_per_sample_section(exact))

    return "\n".join(lines) + "\n"


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

    cm = data["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    p, n = tp + fn, tn + fp

    derived = confusion_metrics(tn, fp, fn, tp)
    table, worst_precision_gap = rebuild_curves(data["threshold_sweep"]["rows"], p, n)

    derived["roc_auc_estimate"] = roc_auc_trapezoid(table)
    derived["average_precision_estimate"] = average_precision(
        table, derived["prevalence_fake"]
    )
    ops = operating_points(table)

    # --- self-checks ---------------------------------------------------------
    at_50 = next(r for r in table if abs(r["threshold"] - 0.50) < 1e-9)
    checks = [
        {
            "name": "precision rebuilt vs reported (worst row)",
            "rebuilt": worst_precision_gap,
            "reference": 0.0,
            "delta": worst_precision_gap,
            "tolerance": TOL_PRECISION,
        },
        {
            "name": "FPR at threshold 0.50 vs confusion matrix",
            "rebuilt": at_50["fpr"],
            "reference": fp / n,
            "delta": abs(at_50["fpr"] - fp / n),
            "tolerance": TOL_FPR,
        },
        {
            "name": "ROC AUC integrated vs measured",
            "rebuilt": derived["roc_auc_estimate"],
            "reference": data["model"]["roc_auc"],
            "delta": abs(derived["roc_auc_estimate"] - data["model"]["roc_auc"]),
            "tolerance": TOL_ROC_AUC,
        },
    ]
    for c in checks:
        c["passed"] = c["delta"] <= c["tolerance"]

    prediction_rows = load_predictions()
    exact = per_sample_metrics(prediction_rows) if prediction_rows else None
    rec = reconcile(data, prediction_rows, exact) if exact else None

    out = {
        "_meta": {
            "generated_by": "eval/derive_metrics.py",
            "source": "eval/results.json",
            "per_sample_source": "eval/predictions.csv" if exact else None,
            "inference_required": False,
            "exact": [
                "mcc",
                "cohens_kappa",
                "balanced_accuracy",
                "youdens_j",
                "specificity_tnr",
                "false_positive_rate",
                "false_negative_rate",
                "negative_predictive_value",
                "prevalence_fake",
                "per-threshold tp/fp/fpr/precision",
            ],
            "estimated": [
                "roc_auc_estimate",
                "average_precision_estimate",
            ],
            "estimate_note": (
                "Integrated over the 19 swept thresholds rather than all 1283 "
                "points, so these are close but not exact. The measured ROC AUC "
                "in results.json is the authoritative one."
            ),
        },
        "derived": derived,
        "operating_points": ops,
        "reconstructed_curve": table,
        "self_checks": checks,
        "per_sample": exact,
        "reconciliation": rec,
    }

    (HERE / "metrics.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    (HERE / "metrics.md").write_text(
        build_markdown(data, derived, table, ops, checks, exact, rec),
        encoding="utf-8",
    )

    # --- console summary -----------------------------------------------------
    print("Derived from results.json (no inference):\n")
    print(f"  MCC                        {derived['mcc']:.4f}")
    print(f"  Cohen's kappa              {derived['cohens_kappa']:.4f}")
    print(f"  Balanced accuracy          {derived['balanced_accuracy']:.4f}")
    print(f"  Specificity (TNR)          {derived['specificity_tnr']:.4f}")
    print(f"  False positive rate        {derived['false_positive_rate']:.4f}")
    print(f"  Negative predictive value  {derived['negative_predictive_value']:.4f}")
    print(f"  Youden's J                 {derived['youdens_j']:.4f}")
    print(
        f"  PR AUC (estimate)          {derived['average_precision_estimate']:.4f}"
        f"   [no-skill baseline {derived['prevalence_fake']:.4f}]"
    )

    print("\nOperating points (recall target -> FPR):")
    for o in ops:
        if o["achievable"]:
            print(
                f"  recall >= {o['recall_target']:.0%}  thr={o['threshold']:.2f}  "
                f"recall={o['recall_achieved']:.3f}  FPR={o['fpr']:.3f}  "
                f"precision={o['precision']:.3f}"
            )
        else:
            print(f"  recall >= {o['recall_target']:.0%}  not reachable")

    if rec:
        print("\n" + "=" * 68)
        print(f"Committed weights vs published numbers: {rec['verdict'].upper()}")
        print("=" * 68)
        print(
            f"  accuracy  {exact['accuracy']:.4f} vs {data['model']['accuracy']:.4f}"
            f"   ({rec['deltas']['accuracy']:+.4f})"
        )
        print(
            f"  macro F1  {exact['macro_f1']:.4f} vs {data['model']['macro_f1']:.4f}"
            f"   ({rec['deltas']['macro_f1']:+.4f})"
        )
        print(
            f"  ROC AUC   {exact['roc_auc_exact']:.4f} vs "
            f"{data['model']['roc_auc']:.4f}   ({rec['deltas']['roc_auc']:+.4f})"
        )
        if not rec["threshold_dependent_numbers_comparable"]:
            eq = rec["equivalent_threshold"]
            print(
                f"\n  These predictions match the measured run's flagged share "
                f"({rec['published_flagged_rate_at_0.50']:.1%})\n"
                f"  at a cutoff of {eq['threshold']:.2f}, not 0.50. Threshold-"
                f"dependent numbers\n  from results.json do not describe the "
                f"committed weights."
            )

    if exact:
        b = exact["macro_f1_bootstrap"]
        print("\nFrom predictions.csv (exact):")
        print(f"  Brier score                {exact['brier_score']:.4f}")
        print(f"  ROC AUC (exact)            {exact['roc_auc_exact']:.4f}")
        print(f"  Average precision (exact)  {exact['average_precision_exact']:.4f}")
        print(
            f"  Macro F1 95% CI            {b['ci_lower_95']:.4f} - "
            f"{b['ci_upper_95']:.4f}"
        )
        worst = min(
            (s for s in exact["slices"]["party_affiliation"] if s["interpretable"]),
            key=lambda s: s["macro_f1"],
            default=None,
        )
        if worst:
            print(
                f"  Worst party slice          {worst['slice']} "
                f"(macro F1 {worst['macro_f1']:.4f}, n={worst['n']})"
            )
    else:
        print(
            "\nper-sample metrics (Brier, slices, bootstrap CI): skipped, "
            "eval/predictions.csv not present"
        )

    print("\nSelf-checks:")
    for c in checks:
        print(
            f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: "
            f"delta={c['delta']:.4f} (tolerance {c['tolerance']:.3f})"
        )

    print("\nWrote eval/metrics.json and eval/metrics.md")

    if not all(c["passed"] for c in checks):
        print(
            "\nSelf-checks failed - the reconstruction does not reproduce the "
            "independently measured values.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
