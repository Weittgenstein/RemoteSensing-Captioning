import src.finetuning.meteor_fix
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

def compute_coco_metrics(references, predictions):
    """
    Evaluate generated captions using COCO metrics.

    Args:
        references:
            dict[str, list[str]]
            image_id -> five reference captions

        predictions:
            dict[str, str]
            image_id -> one generated caption

    Returns:
        overall:
            dict[str, float]
            Corpus-level metric scores.

        per_image:
            dict[str, dict[str, float]]
            Individual image-level scores.
    """

    if not references:
        raise ValueError("Cannot evaluate an empty dataset")

    # Ensure predictions and references have identical image IDs.
    if set(references) != set(predictions):
        missing = set(references) - set(predictions)
        extra = set(predictions) - set(references)

        raise ValueError(
            f"Prediction IDs do not match references. "
            f"Missing={len(missing)}, extra={len(extra)}"
        )

    ids = sorted(references.keys(), key=int)

    gts = {}
    res = {}

    for image_id in ids:
        refs = references[image_id]
        prediction = predictions[image_id]

        if len(refs) != 5 or not all(
            isinstance(ref, str) for ref in refs
        ):
            raise ValueError(
                f"Invalid references for image {image_id}"
            )

        if not isinstance(prediction, str):
            raise ValueError(
                f"Invalid prediction for image {image_id}"
            )

        gts[image_id] = [
            {"caption": ref}
            for ref in refs
        ]

        res[image_id] = [
            {"caption": prediction}
        ]

    # --------------------------------------------------
    # 1. Unified tokenization
    # --------------------------------------------------

    tokenizer = PTBTokenizer()

    gts = tokenizer.tokenize(gts)
    res = tokenizer.tokenize(res)

    # --------------------------------------------------
    # 2. COCO evaluation metrics
    # --------------------------------------------------

    scorers = [
        (
            Bleu(4),
            ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"],
        ),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE-L"),
        (Cider(), "CIDEr"),
    ]

    overall = {}
    per_image = {
        image_id: {}
        for image_id in ids
    }

    # --------------------------------------------------
    # 3. Compute metrics
    # --------------------------------------------------

    for scorer, names in scorers:
        score, individual_scores = scorer.compute_score(
            gts, res
        )

        if isinstance(names, list):
            # BLEU returns four scores.
            for name, value, image_scores in zip(
                names, score, individual_scores
            ):
                overall[name] = float(value)

                for image_id, image_score in zip(
                    ids, image_scores
                ):
                    per_image[image_id][name] = float(
                        image_score
                    )

        else:
            overall[names] = float(score)

            for image_id, image_score in zip(
                ids, individual_scores
            ):
                per_image[image_id][names] = float(
                    image_score
                )

    return overall, per_image
