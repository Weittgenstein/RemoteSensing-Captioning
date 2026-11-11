"""
Re-score saved Track B prediction files with the unified evaluation pipeline.

Use this after fixing the evaluation environment: it needs no GPU and no model,
only the saved *_predictions.json files.

Location:  src/finetuning/rescore_predictions.py      Run from the repository root.

    # Validation metrics of finished runs (rewrites <run>/val_metrics.json)
    python -m src.finetuning.rescore_predictions --runs \
        results/blip_zeroshot results/blip_base_full \
        results/blip_freeze_vision results/blip_no_rotate_aug

    # Rotation-robustness summaries (rewrites <name>_rotation_summary.json)
    python -m src.finetuning.rescore_predictions \
        --rotation_dir /content/drive/MyDrive/rsicd_runs/rotation_eval \
        --rotation_names blip_base_full blip_no_rotate_aug
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import src.finetuning.meteor_fix  # noqa: E402,F401  (JVM stdout fix for PTBTokenizer and METEOR)
from src.evaluation.evaluate import evaluate  # noqa: E402

VIEW_ORDER = ["rot0", "rot90", "rot180", "rot270",
              "flip_rot0", "flip_rot90", "flip_rot180", "flip_rot270"]


def rescore_run(run_dir):
    run_dir = Path(run_dir)
    results = evaluate(str(run_dir / "val_predictions.json"), "val")
    (run_dir / "val_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"{run_dir.name:<22} Full CIDEr {results['full']['metrics']['CIDEr']:.4f} | "
          f"Clean CIDEr {results['clean']['metrics']['CIDEr']:.4f} | "
          f"Full BLEU-4 {results['full']['metrics']['BLEU-4']:.4f}")


def rescore_rotation(rotation_dir, name):
    rotation_dir = Path(rotation_dir)
    summary_path = rotation_dir / f"{name}_rotation_summary.json"
    old = json.loads(summary_path.read_text()) if summary_path.exists() else {"views": []}
    old_rows = {r["view"]: r for r in old["views"]}

    views = [v for v in VIEW_ORDER if (rotation_dir / f"{name}_{v}_predictions.json").exists()]
    preds = {v: json.loads((rotation_dir / f"{name}_{v}_predictions.json").read_text()) for v in views}
    original = preds["rot0"]

    rows = []
    for view in views:
        results = evaluate(str(rotation_dir / f"{name}_{view}_predictions.json"), "val")
        same = sum(preds[view][i] == original[i] for i in original) / len(original)
        row = {
            "model": name,
            "checkpoint_epoch": old_rows.get(view, {}).get("checkpoint_epoch"),
            "view": view,
            "num_beams": old_rows.get(view, {}).get("num_beams"),
            "same_caption_as_original": same,
            "metrics": {g: results[g]["metrics"] for g in ("full", "clean")},
        }
        rows.append(row)
        print(f"{name} {view:>12} | same {same:.1%} | Full CIDEr {row['metrics']['full']['CIDEr']:.4f} | "
              f"Clean CIDEr {row['metrics']['clean']['CIDEr']:.4f}")

    changed = [i for i in original if any(preds[v][i] != original[i] for v in views)]
    examples = {i: {v: preds[v][i] for v in views} for i in changed[:10]}
    summary_path.write_text(json.dumps({"views": rows, "changed_examples": examples},
                                       indent=2, ensure_ascii=False))
    print("Saved", summary_path)


def main():
    p = argparse.ArgumentParser(description="Re-score saved Track B predictions")
    p.add_argument("--runs", nargs="*", default=[], help="Run folders containing val_predictions.json")
    p.add_argument("--rotation_dir", default=None)
    p.add_argument("--rotation_names", nargs="*", default=[])
    args = p.parse_args()

    for run in args.runs:
        rescore_run(run)
    for name in args.rotation_names:
        rescore_rotation(args.rotation_dir, name)


if __name__ == "__main__":
    main()
