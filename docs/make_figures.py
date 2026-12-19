"""
Generate the result charts used in README.md (saved to docs/images/).

Run from the project folder after training:
    python docs/make_figures.py
"""

import importlib.util
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT, exist_ok=True)

# Palette (validated default categorical slots 1-2, light mode)
SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"     # series 1
ORANGE = "#f47230"   # series 2

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "legend.frameon": False,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def load_module():
    spec = importlib.util.spec_from_file_location(
        "digit_recognizer", os.path.join(ROOT, "digit_recognizer.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_mnist_test():
    path = os.path.expanduser("~/.keras/datasets/mnist.npz")
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------------------
# 1. Training curves (two panels, one measure each - no dual axis)
# ---------------------------------------------------------------------------

def training_curves():
    history = np.genfromtxt(
        os.path.join(ROOT, "training_history.csv"), delimiter=",", names=True
    )
    epoch = history["epoch"]

    fig, (ax_loss, ax_err) = plt.subplots(1, 2, figsize=(11, 4.2))

    panels = [
        (ax_loss, "Loss (cross-entropy)", history["train_loss"],
         history["test_loss"], "{:.3f}"),
        (ax_err, "Error rate (%)", 100 * (1 - history["train_accuracy"]),
         100 * (1 - history["test_accuracy"]), "{:.2f} %"),
    ]

    for ax, title, train, test, fmt in panels:
        ax.plot(epoch, train, color=BLUE, linewidth=2, label="Training")
        ax.plot(epoch, test, color=ORANGE, linewidth=2, label="Test")
        ax.scatter(epoch[-1:], train[-1:], s=40, color=BLUE,
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.scatter(epoch[-1:], test[-1:], s=40, color=ORANGE,
                   edgecolor=SURFACE, linewidth=2, zorder=3)

        # Direct labels at the line ends (text in text colour)
        ax.annotate("Training  " + fmt.format(train[-1]),
                    (epoch[-1], train[-1]), xytext=(8, -4),
                    textcoords="offset points", fontsize=9.5, color=TEXT,
                    va="center")
        ax.annotate("Test  " + fmt.format(test[-1]),
                    (epoch[-1], test[-1]), xytext=(8, 6),
                    textcoords="offset points", fontsize=9.5, color=TEXT,
                    va="center")

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, epoch[-1] + 4.5)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right")

    fig.text(
        0.0, -0.04,
        "Epochs 1-19 train on randomly distorted images (data augmentation), so their "
        "training error is higher than the test error;\nepoch 20 trains on the original "
        "images. Test values are measured on the 10,000 unseen test images.",
        fontsize=9, color=MUTED,
    )
    fig.tight_layout(w_pad=3)
    save(fig, "training_curves.png")


# ---------------------------------------------------------------------------
# 2. Confusion matrix (errors only) and 3. per-digit error rate
# ---------------------------------------------------------------------------

def confusion_and_per_class(dr, x_test, y_test, predictions):
    matrix = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_test, predictions):
        matrix[true, pred] += 1

    # --- confusion matrix of the mistakes (diagonal = correct, shown apart)
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)

    blues = LinearSegmentedColormap.from_list(
        "blues", ["#f4f8fd", "#a9cbf2", BLUE, "#0b3f7e"]
    )

    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    masked = np.ma.masked_where(np.eye(10, dtype=bool), errors)
    image = ax.imshow(masked, cmap=blues, vmin=0, vmax=max(1, errors.max()))
    ax.grid(False)

    for t in range(10):
        for p in range(10):
            if t == p:
                ax.add_patch(plt.Rectangle((p - 0.5, t - 0.5), 1, 1,
                                           color="#eeeeee", zorder=1))
                ax.text(p, t, f"{matrix[t, p]}", ha="center", va="center",
                        fontsize=7.5, color=MUTED, zorder=2)
            elif errors[t, p]:
                dark = errors[t, p] > 0.55 * errors.max()
                ax.text(p, t, str(errors[t, p]), ha="center", va="center",
                        fontsize=9, color="white" if dark else TEXT,
                        fontweight="semibold" if dark else "normal")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(f"Where the {errors.sum()} test errors go")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("Number of misclassified test images")
    bar.outline.set_visible(False)

    fig.text(0.0, -0.01,
             "Grey diagonal: correctly classified images per digit.",
             fontsize=9, color=MUTED)
    save(fig, "confusion_matrix.png")

    # --- per-digit error rate
    totals = matrix.sum(axis=1)
    rates = 100 * (totals - np.diag(matrix)) / totals
    overall = 100 * (predictions != y_test).mean()

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(10), rates, width=0.6, color=BLUE, zorder=2)
    ax.axhline(overall, color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
               zorder=3)
    ax.text(-0.45, overall + 0.03, f"overall {overall:.2f} %",
            va="bottom", ha="left", fontsize=9, color=MUTED)

    for digit, rate in enumerate(rates):
        ax.text(digit, rate + 0.04, f"{rate:.1f}", ha="center",
                va="bottom", fontsize=9, color=TEXT)

    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Test error rate (%)")
    ax.set_title("Test error rate per digit")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, rates.max() * 1.25)
    save(fig, "per_digit_error.png")


# ---------------------------------------------------------------------------
# 4. Examples of mistakes
# ---------------------------------------------------------------------------

def misclassified(x_test, y_test, predictions, probabilities):
    wrong = np.nonzero(predictions != y_test)[0]
    # The most confident mistakes first: the most "interesting" ones
    wrong = wrong[np.argsort(-probabilities[predictions[wrong], wrong])][:24]

    cols = 8
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.8))

    for ax, index in zip(axes.ravel(), wrong):
        ax.imshow(255 - x_test[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"true {y_test[index]} → {predictions[index]}\n"
            f"{probabilities[predictions[index], index]:.0%}",
            fontsize=8.5, loc="center", pad=4,
            fontweight="normal", color=TEXT,
        )
    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle("Misclassified test images (most confident mistakes first)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout(h_pad=1.6)
    save(fig, "misclassified.png")


# ---------------------------------------------------------------------------
# 5. Before / after
# ---------------------------------------------------------------------------

def before_after():
    # Measured values (see README, "How the model works"): the original
    # 784-128-10 model with the original preprocessing, versus the current
    # model and preprocessing, on 1,000 MNIST test digits drawn as large dark
    # strokes on white and passed through the full application pipeline.
    groups = ["MNIST test set\n(28×28 images)", "App: normal\nstroke",
              "App: thin\nstroke", "App: thick\nstroke"]
    before = [92.19, 66.5, 45.2, 69.1]
    after = [98.96, 96.8, 77.5, 97.3]

    x = np.arange(len(groups))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    # 2px surface gap between neighbouring bars
    ax.bar(x - width / 2 - 0.01, before, width, color=ORANGE, zorder=2,
           label="Initial version")
    ax.bar(x + width / 2 + 0.01, after, width, color=BLUE, zorder=2,
           label="Current version")

    for i in range(len(groups)):
        ax.text(x[i] - width / 2 - 0.01, before[i] + 1, f"{before[i]:.1f}",
                ha="center", fontsize=9, color=TEXT)
        ax.text(x[i] + width / 2 + 0.01, after[i] + 1, f"{after[i]:.1f}",
                ha="center", fontsize=9, color=TEXT, fontweight="semibold")

    ax.set_xticks(x, groups)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Accuracy before and after the improvements")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "before_after.png")


def main():
    dr = load_module()
    model = dr.build_model(os.path.join(ROOT, "mnist_model.npz"))

    _, _, x_test, y_test = load_mnist_test()
    inputs = (x_test.reshape(-1, 784).T / 255.0).astype(np.float32)
    probabilities = model.forward(inputs)
    predictions = np.argmax(probabilities, axis=0)

    training_curves()
    confusion_and_per_class(dr, x_test, y_test, predictions)
    misclassified(x_test, y_test, predictions, probabilities)
    before_after()


if __name__ == "__main__":
    main()
