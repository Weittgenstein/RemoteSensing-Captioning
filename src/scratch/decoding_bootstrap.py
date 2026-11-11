import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import load_predictions
from src.evaluation.metrics import compute_coco_metrics
from src.evaluation.references import load_reference_sets


def per_image_cider(references, predictions_path, cache):
    path = str(Path(predictions_path))

    if path not in cache:
        predictions = load_predictions(path)

        if set(predictions) != set(references):
            raise ValueError(f"Prediction IDs do not match: {path}")

        _, per_image = compute_coco_metrics(references, predictions)
        cache[path] = {
            image_id: scores["CIDEr"]
            for image_id, scores in per_image.items()
        }

    return cache[path]


def paired_bootstrap(differences, n_boot, rng):
    n = len(differences)
    indices = rng.integers(0, n, size=(n_boot, n))
    means = differences[indices].mean(axis=1)

    low, high = np.percentile(means, [2.5, 97.5])

    # Two-sided bootstrap p-value: how often the resampled mean
    # falls on the other side of zero.
    if differences.mean() >= 0:
        p_value = 2 * np.mean(means <= 0)
    else:
        p_value = 2 * np.mean(means >= 0)

    return float(low), float(high), float(min(p_value, 1.0))


def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap test on per-image CIDEr"
    )
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "BASELINE", "CANDIDATE"),
        help="Label, baseline predictions, candidate predictions",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="runs/decoding_bootstrap.json")
    args = parser.parse_args()

    references, groups = load_reference_sets("val")
    clean_ids = set(groups["clean"])

    rng = np.random.default_rng(args.seed)
    cache = {}
    rows = []

    print("=== Paired Bootstrap: per-image CIDEr ===")
    print(f"Resamples: {args.n_boot} | Seed: {args.seed}\n")

    for label, baseline_path, candidate_path in args.pair:
        baseline = per_image_cider(references, baseline_path, cache)
        candidate = per_image_cider(references, candidate_path, cache)

        for group, ids in [
            ("full", sorted(references)),
            ("clean", sorted(clean_ids)),
        ]:
            base = np.array([baseline[i] for i in ids])
            cand = np.array([candidate[i] for i in ids])
            diff = cand - base

            low, high, p_value = paired_bootstrap(diff, args.n_boot, rng)

            row = {
                "label": label,
                "group": group,
                "num_images": len(ids),
                "baseline": str(baseline_path),
                "candidate": str(candidate_path),
                "baseline_cider": float(base.mean()),
                "candidate_cider": float(cand.mean()),
                "difference": float(diff.mean()),
                "ci_low": low,
                "ci_high": high,
                "p_value": p_value,
                "significant": bool(low > 0 or high < 0),
                "images_better": int((diff > 1e-9).sum()),
                "images_worse": int((diff < -1e-9).sum()),
                "images_same": int((np.abs(diff) <= 1e-9).sum()),
            }
            rows.append(row)

            verdict = "significant" if row["significant"] else "not significant"
            print(
                f"{label:<14} {group.upper():<5} "
                f"{row['baseline_cider']:.4f} -> {row['candidate_cider']:.4f} "
                f"| diff {row['difference']:+.4f} "
                f"[{low:+.4f}, {high:+.4f}] p={p_value:.3f} "
                f"| better/worse/same "
                f"{row['images_better']}/{row['images_worse']}/"
                f"{row['images_same']} | {verdict}"
            )
        print()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            {"n_boot": args.n_boot, "seed": args.seed, "pairs": rows},
            f,
            indent=2,
        )

    print("Saved:", output)


if __name__ == "__main__":
    main()
