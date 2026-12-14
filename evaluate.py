import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)

from data_loader import load_test

# each name loads models/<name>.keras and models/<name>_history.csv
MODEL_NAMES = ["baseline_cnn","cnn_3layers","cnn_3layers_augmented","cnn_3layers_weights","cnn_3layers_both","cnn_4layers","mobilenetv3small", "mobilenet_tl"]

def load_test_arrays():
    test_ds = load_test()
    x = np.concatenate([xb.numpy() for xb, _ in test_ds])
    y = np.concatenate([yb.numpy() for _, yb in test_ds])
    return x, y, test_ds.class_names


def finish(fig_path=None):
    # save the current figure if a path is given, otherwise show it
    if fig_path:
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        plt.savefig(fig_path, dpi=120, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def best_epoch_row(h):
    # the epoch ModelCheckpoint kept: lowest val_loss
    return h.loc[h["val_loss"].idxmin()]


def plot_learning_curves(name, fig_path=None):
    path = f"models/{name}_history.csv"
    if not os.path.exists(path):
        print(f"no {path}, skipping learning curves (add CSVLogger in train.py)")
        return
    h = pd.read_csv(path)
    best = best_epoch_row(h)
    best_ep = int(best["epoch"]) + 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(h["epoch"] + 1, h[metric], label="train")
        ax.plot(h["epoch"] + 1, h["val_" + metric], label="val")
        ax.axvline(best_ep, color="gray", linestyle="--", label=f"best epoch ({best_ep})")
        ax.scatter(best_ep, best["val_" + metric], color="red", zorder=3,
                   label=f"val_{metric} = {best['val_' + metric]:.3f}")
        ax.set_title(f"{name}: {metric}")
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    finish(fig_path)


def plot_confusion_matrix(name, y_true, y_pred, class_names, fig_path=None):
    # rows normalized to 1: each row shows where the images of one true class ended up,
    # so small classes like disgust are as readable as happy
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", values_format=".2f", colorbar=False)
    plt.title(f"{name} (test set, rows = true class)")
    plt.tight_layout()
    finish(fig_path)


def plot_examples(name, x, y_true, probs, class_names, seed=0, fig_path=None):
    rng = np.random.default_rng(seed)
    y_pred = probs.argmax(axis=1)
    plt.figure(figsize=(14, 3))
    for c, cls in enumerate(class_names):
        i = rng.choice(np.where(y_true == c)[0])
        plt.subplot(1, len(class_names), c + 1)
        plt.imshow(x[i].squeeze(), cmap="gray")
        color = "green" if y_pred[i] == c else "red"
        plt.title(f"true: {cls}\npred: {class_names[y_pred[i]]} ({probs[i].max():.0%})", color=color, fontsize=9)
        plt.axis("off")
    plt.suptitle(name)
    plt.tight_layout()
    finish(fig_path)


def compute_metrics(y_true, y_pred, class_names):
    row = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro"),
        "macro_recall": recall_score(y_true, y_pred, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }
    per_class = dict(zip(class_names, f1_score(y_true, y_pred, average=None)))
    return row, per_class


def training_stats(name):
    # epochs run + training time, from models/<name>_history.csv (epoch_time logged by EpochTimer in train.py)
    path = f"models/{name}_history.csv"
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {"epochs": np.nan, "best_epoch": np.nan, "best_val_loss": np.nan,
                "best_val_acc": np.nan, "train_time_s": np.nan, "s_per_epoch": np.nan}
    h = pd.read_csv(path)
    best = best_epoch_row(h)
    t = h["epoch_time"].sum() if "epoch_time" in h else np.nan
    return {
        "epochs": len(h),
        "best_epoch": int(best["epoch"]) + 1,
        "best_val_loss": best["val_loss"],
        "best_val_acc": best["val_accuracy"],
        "train_time_s": t,
        "s_per_epoch": t / len(h),
    }


def evaluate(model_names=MODEL_NAMES, plots=True, save_path="models/comparison.csv", fig_dir=None):
    # fig_dir: save plots as <fig_dir>/<name>_*.png instead of showing them
    x, y_true, class_names = load_test_arrays()
    summary, per_class_f1 = {}, {}

    for name in model_names:
        model = keras.models.load_model(f"models/{name}.keras")
        probs = model.predict(x, verbose=0)
        y_pred = probs.argmax(axis=1)

        print(f"\n {name} ")
        print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

        summary[name], per_class_f1[name] = compute_metrics(y_true, y_pred, class_names)
        summary[name]["params"] = model.count_params()
        summary[name].update(training_stats(name))

        if plots:
            path = (lambda kind: os.path.join(fig_dir, f"{name}_{kind}.png")) if fig_dir else (lambda kind: None)
            plot_learning_curves(name, path("learning_curves"))
            plot_confusion_matrix(name, y_true, y_pred, class_names, path("confusion_matrix"))
            plot_examples(name, x, y_true, probs, class_names, fig_path=path("examples"))

    summary = pd.DataFrame(summary).T
    for col in ["params", "epochs", "best_epoch"]:
        summary[col] = summary[col].astype("Int64")
    per_class_f1 = pd.DataFrame(per_class_f1).T

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200, "display.max_columns", None):
        print("\ncomparison (test set)")
        print(summary.sort_values("macro_f1", ascending=False))
        print("\nF1 per class ")
        print(per_class_f1)

    if save_path:
        summary.join(per_class_f1.add_prefix("f1_")).to_csv(save_path)
        print(f"\nsaved to {save_path}")

    return summary, per_class_f1


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate trained models on the test set")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, help="model names (default: all)")
    parser.add_argument("--save-figs", metavar="DIR", help="save plots as PNG files in DIR instead of showing them")
    parser.add_argument("--no-csv", action="store_true", help="don't overwrite models/comparison.csv")
    args = parser.parse_args()
    evaluate(args.models, save_path=None if args.no_csv else "models/comparison.csv", fig_dir=args.save_figs)
