import sys
from pathlib import Path

import src.scratch.train_baseline as base
import src.scratch.train_v2 as train_v2


# ---------------------------------------------------------
# Per-epoch snapshots for checkpoint-selection analysis
# ---------------------------------------------------------
#
# Training is identical to train_v2.py. The only addition:
# whenever latest.pt is written (once per epoch), the model
# weights of that epoch are also saved to
# <output-dir>/epochs/epoch_XX.pt, so that every epoch can be
# decoded and scored afterwards (see epoch_eval.py).

def save_epoch_snapshots():
    original_save = base.atomic_save_checkpoint

    def save_with_snapshot(state, path):
        original_save(state, path)

        path = Path(path)

        if path.name != "latest.pt":
            return

        epoch = state["epoch"]
        last = state["history"][-1]

        snapshot = {
            "model_state": state["model_state"],
            "itos": state["itos"],
            "epoch": epoch,
            "train_loss": last["train_loss"],
            "val_loss": last["val_loss"],
            "model_config": state["model_config"],
        }

        original_save(
            snapshot,
            path.parent / "epochs" / f"epoch_{epoch:02d}.pt",
        )

    # train_v2.use_v2_model() wraps this function again, so the
    # snapshot also carries "architecture": "v2_resnet18".
    base.atomic_save_checkpoint = save_with_snapshot


def main():
    save_epoch_snapshots()

    print("=== Saving per-epoch snapshots to <output-dir>/epochs ===")

    # All arguments (--config, --augment, --output-dir, ...)
    # are handled by train_v2.py unchanged.
    train_v2.main()


if __name__ == "__main__":
    sys.exit(main())
