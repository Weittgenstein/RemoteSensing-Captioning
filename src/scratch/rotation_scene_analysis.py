import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data.rsicd_dataset import DEFAULT_DATA_DIR
from src.scratch.rotation_eval import VIEW_NAMES


SCENE_KEYWORDS = {
    "airport": {"airport", "airplane", "airplanes", "plane", "planes",
                "runway", "runways"},
    "bareland": {"bareland", "bare"},
    "baseballfield": {"baseball"},
    "beach": {"beach"},
    "bridge": {"bridge"},
    "center": {"center"},
    "church": {"church"},
    "commercial": {"commercial"},
    "denseresidential": {"residential"},
    "desert": {"desert"},
    "farmland": {"farmland", "farmlands"},
    "forest": {"forest"},
    "industrial": {"industrial", "factory", "factories"},
    "meadow": {"meadow", "meadows", "grassland"},
    "mediumresidential": {"residential"},
    "mountain": {"mountain", "mountains"},
    "park": {"park"},
    "parking": {"parking"},
    "playground": {"playground"},
    "pond": {"pond"},
    "port": {"port", "harbor", "harbour"},
    "railwaystation": {"railway", "station"},
    "resort": {"resort"},
    "river": {"river"},
    "school": {"school"},
    "sparseresidential": {"residential"},
    "square": {"square"},
    "stadium": {"stadium"},
    "storagetanks": {"tank", "tanks", "storage"},
    "viaduct": {"viaduct"},
}

CATEGORIES = [
    "identical", "rephrased", "scene_lost", "scene_found", "both_miss",
]


def tokens(caption):
    return set(re.findall(r"[a-z]+", caption.lower()))


def names_scene(caption, scene):
    return bool(SCENE_KEYWORDS[scene] & tokens(caption))


def load_validation_scenes(data_dir):
    with (Path(data_dir) / "dataset_rsicd.json").open(encoding="utf-8") as f:
        records = [
            r for r in json.load(f)["images"] if r["split"] == "val"
        ]

    scenes, references = {}, {}

    for record in records:
        match = re.match(r"([a-z]+)_\d+\.jpg$", record["filename"])
        if match and match.group(1) in SCENE_KEYWORDS:
            image_id = str(record["imgid"])
            scenes[image_id] = match.group(1)
            references[image_id] = [s["raw"] for s in record["sentences"]]

    return scenes, references


def reliable_classes(scenes, references, threshold):
    """Classes whose reference captions name the scene often enough."""
    hits = defaultdict(lambda: [0, 0])

    for image_id, scene in scenes.items():
        for caption in references[image_id]:
            hits[scene][0] += names_scene(caption, scene)
            hits[scene][1] += 1

    rates = {scene: h / n for scene, (h, n) in hits.items()}
    return rates, {s for s, r in rates.items() if r >= threshold}


def classify(original, rotated, scene):
    if rotated == original:
        return "identical"

    before = names_scene(original, scene)
    after = names_scene(rotated, scene)

    if before and after:
        return "rephrased"
    if before:
        return "scene_lost"
    if after:
        return "scene_found"
    return "both_miss"


def load_views(directory, prefix):
    views = {}

    for view in VIEW_NAMES:
        path = Path(directory) / f"{prefix}_{view}_predictions.json"
        with path.open(encoding="utf-8") as f:
            views[view] = json.load(f)

    return views


def main():
    parser = argparse.ArgumentParser(
        description="Separate rephrasing from scene changes under rotation"
    )
    parser.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "DIR", "PREFIX"),
        help="Label, rotation_eval output directory, and its --name",
    )
    parser.add_argument("--min-reference-hit", type=float, default=0.7)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--output",
        default="results/scratch_rotation_analysis/scene_analysis.json",
    )
    args = parser.parse_args()

    scenes, references = load_validation_scenes(args.data_dir)
    rates, kept = reliable_classes(
        scenes, references, args.min_reference_hit
    )
    image_ids = sorted(
        (i for i, s in scenes.items() if s in kept), key=int
    )

    print("=== Rotation Scene Analysis ===")
    print(f"Validation images with a scene label: {len(scenes)}")
    print(
        f"Classes kept (reference hit >= {args.min_reference_hit:.0%}): "
        f"{len(kept)} of {len(rates)}"
    )
    print("Excluded:", ", ".join(
        f"{s} {rates[s]:.0%}" for s in sorted(set(rates) - kept)
    ))
    print(f"Images analysed: {len(image_ids)}\n")

    rotated_views = VIEW_NAMES[1:]
    results = {}
    per_image = {}

    for label, directory, prefix in args.model:
        views = load_views(directory, prefix)
        original = views["rot0"]

        counts = Counter()
        image_categories = defaultdict(list)

        for image_id in image_ids:
            scene = scenes[image_id]

            for view in rotated_views:
                category = classify(
                    original[image_id], views[view][image_id], scene
                )
                counts[category] += 1
                image_categories[image_id].append(category)

        total = sum(counts.values())

        accuracy = {
            view: sum(
                names_scene(views[view][i], scenes[i]) for i in image_ids
            ) / len(image_ids)
            for view in VIEW_NAMES
        }

        # Scene stability: the rotated view keeps the original's
        # scene correctness, whether or not the wording changes.
        changed = total - counts["identical"]
        stable = (
            counts["identical"] + counts["rephrased"] + counts["both_miss"]
        )

        results[label] = {
            "pairs": total,
            "counts": {c: counts[c] for c in CATEGORIES},
            "shares": {c: counts[c] / total for c in CATEGORIES},
            "exact_match": counts["identical"] / total,
            "scene_stability": stable / total,
            "changed_captions": changed,
            "rephrased_share_of_changed": (
                counts["rephrased"] / changed if changed else 0.0
            ),
            "scene_accuracy_by_view": accuracy,
        }
        per_image[label] = {
            "views": views,
            "categories": image_categories,
        }

        shares = results[label]["shares"]
        print(f"--- {label} ---")
        print(
            "  " + " | ".join(f"{c} {shares[c]:.1%}" for c in CATEGORIES)
        )
        print(
            f"  exact match {results[label]['exact_match']:.1%} | "
            f"scene stability {results[label]['scene_stability']:.1%} | "
            f"rephrased among changed "
            f"{results[label]['rephrased_share_of_changed']:.1%}"
        )
        values = list(accuracy.values())
        print(
            f"  names correct scene: original {accuracy['rot0']:.1%}, "
            f"all views {min(values):.1%} to {max(values):.1%}\n"
        )

    # Qualitative examples: images where the first model loses the scene
    # in at least one view, and images where a later model only rephrases.
    labels = [m[0] for m in args.model]
    examples = {}

    def pick(condition):
        chosen = [i for i in image_ids if condition(i)][: args.examples]
        return [
            {
                "image_id": i,
                "scene": scenes[i],
                "references": references[i],
                "captions": {
                    label: {
                        view: per_image[label]["views"][view][i]
                        for view in VIEW_NAMES
                    }
                    for label in labels
                },
                "categories": {
                    label: per_image[label]["categories"][i]
                    for label in labels
                },
            }
            for i in chosen
        ]

    first = labels[0]
    examples["first_model_loses_scene"] = pick(
        lambda i: "scene_lost" in per_image[first]["categories"][i]
    )

    for label in labels[1:]:
        examples[f"{label}_rephrases_only"] = pick(
            lambda i, label=label: (
                "rephrased" in per_image[label]["categories"][i]
                and all(
                    c in ("identical", "rephrased")
                    for c in per_image[label]["categories"][i]
                )
            )
        )
        examples[f"{label}_loses_scene"] = pick(
            lambda i, label=label: (
                "scene_lost" in per_image[label]["categories"][i]
            )
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "min_reference_hit": args.min_reference_hit,
                "reference_hit_by_class": rates,
                "classes_kept": sorted(kept),
                "num_images": len(image_ids),
                "rotated_views": rotated_views,
                "models": results,
                "examples": examples,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("Saved:", output)


if __name__ == "__main__":
    main()
