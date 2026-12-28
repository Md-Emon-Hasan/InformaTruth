"""Re-run the fine-tuned classifier over the LIAR test split and write the
per-sample predictions that the original training run never persisted.

This is the one script in eval/ that needs a model. Everything else works from
the committed aggregates in results.json. Run this once on a machine with the
model weights available, and the metrics that are currently unavailable -
Brier score, exact average precision, per-slice macro-F1, bootstrap confidence
intervals - unlock automatically: derive_metrics.py picks up predictions.csv
if it is present.

    python eval/regenerate_predictions.py

Writes eval/predictions.csv with one row per test statement, carrying the LIAR
metadata columns (subject, speaker, party, state) alongside the prediction, so
slice metrics need no second join.

Note on provenance: the adapter in fine_tuned_liar_detector/ was committed
separately from the notebook run that produced results.json, and it has not been
possible to verify they are the same checkpoint. After running this, compare the
headline accuracy and macro-F1 against results.json before trusting the two sets
of numbers together - see eval/README.md.
"""

import csv
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

HERE = Path(__file__).resolve().parent
TEST_TSV = BACKEND / "liar_dataset" / "test.tsv"
OUT_CSV = HERE / "predictions.csv"

# The 14 columns of the raw LIAR release, in order.
LIAR_COLS = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# Must match the notebook: REAL = 0, everything else = FAKE = 1.
REAL_LABELS = {"true", "mostly-true"}

BATCH_SIZE = 32


def load_rows():
    if not TEST_TSV.exists():
        raise SystemExit(f"LIAR test split not found at {TEST_TSV}")
    rows = []
    with TEST_TSV.open(encoding="utf-8", newline="") as fh:
        for parts in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(parts) < len(LIAR_COLS):
                continue
            row = dict(zip(LIAR_COLS, parts))
            row["y_true"] = 0 if row["label"] in REAL_LABELS else 1
            rows.append(row)
    if not rows:
        raise SystemExit(f"No usable rows parsed from {TEST_TSV}")
    return rows


def load_model():
    """Same load path as app/models/loader.py: base RoBERTa + PEFT adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import config

    tokenizer = AutoTokenizer.from_pretrained(str(config.MODEL_DIR))
    base = AutoModelForSequenceClassification.from_pretrained(
        config.ROBERTA_BASE_NAME, num_labels=2
    )
    model = PeftModel.from_pretrained(base, str(config.MODEL_DIR))
    model.to(config.DEVICE)
    model.eval()
    return tokenizer, model, torch, config


def main():
    rows = load_rows()
    print(f"Loaded {len(rows)} test statements from {TEST_TSV.name}")

    tokenizer, model, torch, config = load_model()
    print(f"Model loaded on {config.DEVICE}; running inference...")

    p_fake = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]
            enc = tokenizer(
                [r["statement"] for r in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.MAX_LENGTH,
            ).to(config.DEVICE)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            p_fake.extend(probs.cpu().tolist())
            print(
                f"  {min(start + BATCH_SIZE, len(rows))}/{len(rows)}",
                end="\r",
                flush=True,
            )
    print()

    fieldnames = [
        "statement",
        "liar_class",
        "y_true",
        "y_pred",
        "p_fake",
        "subject",
        "speaker",
        "party_affiliation",
        "state_info",
        "context",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row, prob in zip(rows, p_fake):
            writer.writerow(
                {
                    "statement": row["statement"],
                    "liar_class": row["label"],
                    "y_true": row["y_true"],
                    "y_pred": 1 if prob >= 0.5 else 0,
                    "p_fake": f"{prob:.6f}",
                    "subject": row["subject"],
                    "speaker": row["speaker"],
                    "party_affiliation": row["party_affiliation"],
                    "state_info": row["state_info"],
                    "context": row["context"],
                }
            )

    correct = sum(
        1
        for row, prob in zip(rows, p_fake)
        if (1 if prob >= 0.5 else 0) == row["y_true"]
    )
    print(f"Wrote {OUT_CSV.relative_to(BACKEND)} ({len(rows)} rows)")
    print(f"Accuracy on this run: {correct / len(rows):.4f}")
    print(
        "\nCompare that against results.json (0.6446) before quoting the two "
        "together.\nThen re-run: python eval/derive_metrics.py"
    )


if __name__ == "__main__":
    main()
