"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

from statools.stascan._notes import (
    MOMENTUM,
    TUTORIAL_ACC,
    TUTORIAL_CORRECT,
    TUTORIAL_VAL,
)
from statools.stascan._record_params import _num


# ---------------------------------------------------------------- readouts
def _summary(n, classes, class_index, prior_mask, predicted, probabilities,
             train_idx, val_idx, val_correct, val_accuracy, history,
             frame_stats, n_epochs, batch_size, lr, validation_fraction, device):
    """What the run measured, what the model inferred, and which is which."""
    class_counts = {str(name): int(((class_index == c) & prior_mask).sum())
                    for c, name in enumerate(classes)}
    predicted_counts = {str(name): int((predicted == c).sum())
                        for c, name in enumerate(classes)}
    return {
        "n_spots": int(n),
        "n_prior": int(prior_mask.sum()),
        "classes": [str(c) for c in classes],
        "class_counts": class_counts,
        "training": {
            "epochs": int(n_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "momentum": MOMENTUM,
            "loss_first": _num(history["loss"][0]),
            "loss_last": _num(history["loss"][-1]),
            "accuracy_first": _num(history["accuracy"][0]),
            "accuracy_last": _num(history["accuracy"][-1]),
            "val_loss_last": _num(history["val_loss"][-1]),
            "val_accuracy_last": _num(history["val_accuracy"][-1]),
        },
        "history": {key: [_num(v) for v in values]
                    for key, values in history.items()},
        "split": {
            "fraction": float(validation_fraction),
            "train": int(train_idx.size),
            "validation": int(val_idx.size),
        },
        "validation": {
            "n": int(val_idx.size),
            "correct": None if val_correct is None else int(val_correct),
            "accuracy": _num(val_accuracy),
            "tutorial": {"accuracy": TUTORIAL_ACC,
                         "correct": TUTORIAL_CORRECT,
                         "n": TUTORIAL_VAL},
            "note": "held-out prior spots from the same prior the model "
                    "trained on; one draw of one annotation, not an "
                    "independent benchmark",
        },
        "prediction": {
            "classes": predicted_counts,
            "mean_confidence": _num(probabilities.max(axis=1).mean()),
        },
        "frame": frame_stats,
        "evidence": {
            "image": "measured H&E pixels at the input's own resolution; the "
                     "model's input, not expression",
            "coords": "measured spot positions, scaled to image pixels",
            "prior_labels": "measured prior labels; a non-prior spot's label "
                            "is never shown to the model",
            "split": "measured per-class split of the prior; reproducible "
                     "from prior_labels, split_seed and the sorted class order",
            "labels": "model-inferred (VGG16 classifier over H&E patches)",
            "class_index": "model-inferred (argmax of the probabilities)",
            "probabilities": "model-inferred (softmax over the prior's "
                             "classes)",
            "validation_accuracy": "measured on held-out prior spots; the "
                                   "predictions behind it are model-inferred "
                                   "and the split is one draw",
        },
        "device": device,
    }


