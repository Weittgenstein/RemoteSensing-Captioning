import argparse
import json
import sys
from pathlib import Path

import src.scratch.train_baseline as base
from src.scratch.augmentations import MODES, random_orientation
from src.scratch.resnet_model import ScratchResNet18


ARCHITECTURE = "v2_resnet18"

# Config file keys -> train_baseline arguments.
CONFIG_ARGS = {
    "epochs": "--epochs",
    "batch_size": "--batch-size",
    "lr": "--lr",
    "seed": "--seed",
    "num_workers": "--num-workers",
    "precision": "--precision",
    "output_dir": "--output-dir",
    "backup_dir": "--backup-dir",
}


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

def load_config(path):
    if path is None:
        return {}

    with Path(path).open(encoding="utf-8") as f:
        config = json.load(f)

    unknown = set(config) - set(CONFIG_ARGS) - {
        "experiment", "description", "augment",
    }

    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")

    return config


def config_to_args(config):
    args = []

    for key, flag in CONFIG_ARGS.items():
        if config.get(key) is not None:
            args += [flag, str(config[key])]

    return args


def find_output_dir(train_args):
    # argparse keeps the last value, so CLI flags override the config.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir")
    known, _ = parser.parse_known_args(train_args)

    return Path(known.output_dir)


# ---------------------------------------------------------
# 2. Patches applied to train_baseline
# ---------------------------------------------------------

def use_v2_model():
    # main() builds ScratchBaseline(vocab_size, d_model, max_len);
    # ScratchResNet18 takes the same arguments.
    base.ScratchBaseline = ScratchResNet18

    original_save = base.atomic_save_checkpoint

    def save_with_architecture(state, path):
        # Lets build_model() rebuild v2 from best.pt / latest.pt.
        state = dict(state)
        state["model_config"] = {
            **state["model_config"],
            "architecture": ARCHITECTURE,
        }

        original_save(state, path)

    base.atomic_save_checkpoint = save_with_architecture


def use_augmentation(mode):
    if mode == "none":
        return

    original_prepare_batch = base.prepare_batch

    def prepare_batch_augmented(batch, stoi, device, training):
        # Only training batches are augmented.
        if training:
            batch = dict(batch)
            batch["images"] = [
                random_orientation(image, mode)
                for image in batch["images"]
            ]

        return original_prepare_batch(batch, stoi, device, training)

    # run_epoch() looks up prepare_batch
    base.prepare_batch = prepare_batch_augmented


# ---------------------------------------------------------
# 3. Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Improved Model v2 (random-init ResNet18 + v1 decoder). "
            "All other arguments are passed to train_baseline."
        ),
        add_help=False,
    )

    parser.add_argument(
        "--config",
        default=None,
        help="JSON training configuration, e.g. configs/scratch/v2_initial.json",
    )

    parser.add_argument(
        "--augment",
        choices=sorted(MODES),
        default=None,
        help="Orientation augmentation for training images (default: none)",
    )

    v2_args, remaining = parser.parse_known_args()
    is_help = "-h" in remaining or "--help" in remaining

    if is_help:
        parser.print_help()
        print("\n--- train_baseline arguments ---")

    config = load_config(v2_args.config)

    augment = v2_args.augment or config.get("augment", "none")

    if augment not in MODES:
        raise ValueError(f"Unknown augmentation mode: {augment}")

    # Default output dir < config file < command line.
    train_args = (
        ["--output-dir", f"runs/v2_{augment}"]
        + config_to_args(config)
        + remaining
    )

    output_dir = find_output_dir(train_args)
    config_path = output_dir / "v2_config.json"
    resuming = "--resume" in remaining

    # A resumed run must keep its original setup.
    if resuming and config_path.exists():
        with config_path.open(encoding="utf-8") as f:
            previous = json.load(f)

        if previous["augment"] != augment:
            raise ValueError(
                f"This run was trained with --augment {previous['augment']}. "
                "Resume with the same setting."
            )

    existing_run = not resuming and (
        (output_dir / "best.pt").exists()
        or (output_dir / "latest.pt").exists()
    )

    if not is_help and not existing_run:
        output_dir.mkdir(parents=True, exist_ok=True)

        with config_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment": config.get(
                        "experiment", f"v2_resnet18_{augment}"
                    ),
                    "architecture": ARCHITECTURE,
                    "augment": augment,
                    "num_transforms": len(MODES[augment]),
                    "config_file": v2_args.config,
                    "config": config,
                    "train_baseline_args": train_args,
                },
                f,
                indent=2,
            )

    use_v2_model()
    use_augmentation(augment)

    print(f"=== Improved Model v2: {ARCHITECTURE} ===")
    print(f"=== Orientation augmentation: {augment} ===")

    sys.argv = [sys.argv[0]] + train_args
    base.main()


if __name__ == "__main__":
    main()
