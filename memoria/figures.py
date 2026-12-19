"""
Charts for the report (memoria), built from the saved experiment results.
All labels are in Spanish. Saved to memoria/figures/.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "memoria", "figures")

# Validated categorical palette, slots 1-4 in fixed order (light mode)
SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUE, ORANGE = SERIES[0], SERIES[1]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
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
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def pct(x):
    """Spanish decimal comma."""
    return f"{x:.2f}".replace(".", ",")


def load_results():
    results = {}
    for name in os.listdir(RESULTS):
        if name.endswith(".json"):
            with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
                result = json.load(f)
            results[result["name"]] = result
    return results


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def curve(result, key="eval_error"):
    epochs = [h["epoch"] for h in result["history"]]
    values = [100 * h[key] for h in result["history"]]
    return np.array(epochs), np.array(values)


def end_labels(ax, items, min_gap):
    """Direct labels at line ends, nudged apart so they never overlap.
    items: list of (x, y, text)."""
    items = sorted(items, key=lambda i: i[1])
    placed = []
    for x, y, text in items:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)


def bar_labels(ax, bars, values, fmt=pct, offset=0.02, **kw):
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset, fmt(value),
                ha="center", va="bottom", fontsize=8.5, color=TEXT, **kw)


# ---------------------------------------------------------------------------

def fig_learning_rate(r):
    names = ["mlp_lr_0.005", "mlp_lr_0.01", "mlp_base", "mlp_lr_0.05",
             "mlp_lr_0.1"]
    lrs = [0.005, 0.01, 0.02, 0.05, 0.1]
    val = [100 * r[n]["eval_error"] for n in names]
    train = [100 * r[n]["train_error"] for n in names]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(lrs, val, color=BLUE, lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="Validación")
    ax.plot(lrs, train, color=ORANGE, lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5,
            label="Entrenamiento")
    for x, y in zip(lrs, val):
        ax.annotate(pct(y), (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xticks(lrs, [str(l).replace(".", ",") for l in lrs])
    ax.minorticks_off()
    ax.set_xlabel("Tasa de aprendizaje inicial η₀ (escala logarítmica)")
    ax.set_ylabel("Error (%)")
    ax.set_ylim(0, max(val) * 1.25)
    ax.set_title("MLP 256-128: efecto de la tasa de aprendizaje")
    ax.legend(loc="upper right")
    save(fig, "lr.png")


def fig_optimizers(r):
    runs = [
        ("mlp_opt_sgd", "SGD sin momento (η 0,1)"),
        ("mlp_base", "SGD + momento 0,9 (η 0,02, coseno)"),
        ("mlp_schedule_constant", "SGD + momento, η constante"),
        ("mlp_opt_adam", "Adam (η 0,001, coseno)"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    labels = []
    for (name, label), color in zip(runs, SERIES):
        x, y = curve(r[name])
        ax.plot(x, y, color=color, lw=2, label=label)
        labels.append((x[-1], y[-1], pct(y[-1]) + " %"))
    end_labels(ax, labels, min_gap=0.09)
    ax.set_xlim(1, 22.5)
    ax.set_ylim(0.8, 3.2)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Época")
    ax.set_ylabel("Error de validación (%)")
    ax.set_title("MLP 256-128: optimizador y planificación de la tasa")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "optimizadores.png")


def fig_architectures(r):
    runs = [
        ("mlp_arch_128", "128"),
        ("mlp_arch_256", "256"),
        ("mlp_arch_512", "512"),
        ("mlp_act_sigmoid", "256-128 (sigmoide)"),
        ("mlp_base", "256-128"),
        ("mlp_arch_512-256", "512-256"),
        ("mlp_arch_1024-512", "1024-512"),
    ]
    names = [n for n, _ in runs]
    val = [100 * r[n]["eval_error"] for n in names]
    train = [100 * r[n]["train_error"] for n in names]
    y = np.arange(len(runs))

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, val, h, color=BLUE, label="Validación",
            zorder=2)
    ax.barh(y - h / 2 - 0.01, train, h, color=ORANGE, label="Entrenamiento",
            zorder=2)
    for yi, v, n in zip(y, val, names):
        ax.text(v + 0.03, yi + h / 2, f"{pct(v)} %", va="center",
                fontsize=8.5)
        ax.text(2.35, yi, f"{r[n]['parameters']:,}".replace(",", "."),
                va="center", ha="right", fontsize=8, color=MUTED)
    ax.text(2.35, len(runs) - 0.35, "parámetros", ha="right", fontsize=8,
            color=MUTED)
    ax.set_yticks(y, [label for _, label in runs])
    ax.set_xlim(0, 2.4)
    ax.set_xlabel("Error (%)")
    ax.set_ylabel("Capas ocultas")
    ax.grid(axis="y", visible=False)
    ax.set_title("MLP: número de capas y unidades (20 épocas)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, "arquitecturas.png")


def fig_regularisation(r):
    runs = [
        ("mlp_no_augment", "Sin aumento"),
        ("mlp_no_augment_wd", "Sin aumento\n+ L2 (5·10⁻⁴)"),
        ("mlp_base", "Con aumento"),
        ("mlp_dropout", "Aumento\n+ dropout 0,2"),
    ]
    names = [n for n, _ in runs]
    val = [100 * r[n]["eval_error"] for n in names]
    train = [100 * r[n]["train_error"] for n in names]
    x = np.arange(len(runs))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    b1 = ax.bar(x - w / 2 - 0.01, train, w, color=ORANGE, zorder=2,
                label="Entrenamiento")
    b2 = ax.bar(x + w / 2 + 0.01, val, w, color=BLUE, zorder=2,
                label="Validación")
    bar_labels(ax, b1, train)
    bar_labels(ax, b2, val)
    ax.set_xticks(x, [label for _, label in runs])
    ax.set_ylabel("Error (%)")
    ax.set_ylim(0, max(val) * 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_title("MLP 256-128: sobreaprendizaje y regularización")
    ax.legend(loc="upper right")
    save(fig, "regularizacion.png")


def fig_epochs_batch(r):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, runs, title, xlabel in [
        (a1, [("mlp_epochs_10", "10"), ("mlp_base", "20"),
              ("mlp_epochs_40", "40")], "Número de épocas", "Épocas"),
        (a2, [("mlp_batch_32", "32"), ("mlp_base", "64"),
              ("mlp_batch_128", "128")], "Tamaño del minilote", "Ejemplos por lote"),
    ]:
        vals = [100 * r[n]["eval_error"] for n, _ in runs]
        bars = ax.bar(range(3), vals, 0.55, color=BLUE, zorder=2)
        bar_labels(ax, bars, vals)
        for i, (n, _) in enumerate(runs):
            ax.text(i, 0.06, f"{r[n]['training_time']:.0f} s", ha="center",
                    fontsize=8, color="white")
        ax.set_xticks(range(3), [label for _, label in runs])
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    a1.set_ylabel("Error de validación (%)")
    a1.set_ylim(0, 1.9)
    fig.text(0, -0.03, "Texto blanco en cada barra: tiempo de entrenamiento.",
             fontsize=8, color=MUTED)
    fig.tight_layout(w_pad=2)
    save(fig, "epocas_lote.png")


def fig_mlp_vs_cnn(r):
    runs = [
        ("mlp_base", "MLP 256-128 (base)"),
        ("mlp_combined", "MLP 512-256 (combinación)"),
        ("cnn_no_augment", "CNN sin aumento"),
        ("cnn_base", "CNN con aumento"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    labels = []
    for (name, label), color in zip(runs, SERIES):
        x, y = curve(r[name])
        ax.plot(x, y, color=color, lw=2, label=label)
        labels.append((x[-1], y[-1], pct(y[-1]) + " %"))
    end_labels(ax, labels, min_gap=0.08)
    ax.set_xlim(1, 44)
    ax.set_ylim(0.4, 3.0)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
    ax.set_xlabel("Época")
    ax.set_ylabel("Error de validación (%)")
    ax.set_title("Perceptrón multicapa frente a red convolutiva")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "mlp_vs_cnn.png")


def fig_final_summary(rows):
    """rows: list of (label, test_error_percent), shown best at the top."""
    rows = sorted(rows, key=lambda row: -row[1])
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.0))
    y = np.arange(len(rows))
    values = [v for _, v in rows]
    bars = ax.barh(y, values, 0.6, color=BLUE, zorder=2)
    for bar, value in zip(bars, values):
        ax.text(value * 1.06, bar.get_y() + bar.get_height() / 2,
                f"{pct(value)} %", va="center", fontsize=8.5)
    ax.axvline(2.0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=3)
    ax.axvline(0.3, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=3)
    ax.text(2.0 * 1.05, len(rows) - 0.4, "2 %: nota mínima de resultados",
            fontsize=8, color=MUTED, va="top")
    ax.text(0.3 * 1.05, len(rows) - 0.4, "0,3 %: nota máxima", fontsize=8,
            color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 5, 10], ["0,3", "0,5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.25, 14)
    ax.set_yticks(y, [label for label, _ in rows])
    ax.set_xlabel("Error sobre el conjunto de prueba (%, escala logarítmica)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Error sobre el conjunto de prueba de todas las redes")
    save(fig, "resumen_final.png")


def fig_final_curves(r, names_labels):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    labels = []
    for (name, label), color in zip(names_labels, SERIES):
        x, y = curve(r[name])
        ax.plot(x, y, color=color, lw=2, label=label)
        labels.append((x[-1], y[-1], f"{label}: {pct(y[-1])} %"))
    end_labels(ax, labels, min_gap=0.13)
    max_epoch = max(len(r[n]["history"]) for n, _ in names_labels)
    ax.set_xlim(1, max_epoch * 1.3)
    ax.set_ylim(0.3, 2.5)
    ax.set_xlabel("Época")
    ax.set_ylabel("Error de prueba (%)")
    ax.set_title("Modelos finales: error de prueba durante el entrenamiento")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "curvas_finales.png")


def fig_confusion(y_true, y_pred, title):
    matrix = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)

    cmap = LinearSegmentedColormap.from_list(
        "azules", ["#f4f8fd", "#a9cbf2", BLUE, "#0b3f7e"])
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    masked = np.ma.masked_where(np.eye(10, dtype=bool), errors)
    image = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, errors.max()))
    ax.grid(False)
    for t in range(10):
        for p in range(10):
            if t == p:
                ax.add_patch(plt.Rectangle((p - 0.5, t - 0.5), 1, 1,
                                           color="#eeeeee", zorder=1))
                ax.text(p, t, str(matrix[t, p]), ha="center", va="center",
                        fontsize=7, color=MUTED, zorder=2)
            elif errors[t, p]:
                dark = errors[t, p] > 0.55 * errors.max()
                ax.text(p, t, str(errors[t, p]), ha="center", va="center",
                        fontsize=8.5, color="white" if dark else TEXT)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Dígito predicho")
    ax.set_ylabel("Dígito real")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("Imágenes mal clasificadas")
    bar.outline.set_visible(False)
    save(fig, "confusion.png")
    return matrix


def fig_misclassified(images, y_true, y_pred, confidence, limit=None):
    wrong = np.nonzero(y_pred != y_true)[0]
    wrong = wrong[np.argsort(-confidence[wrong])]
    if limit:
        wrong = wrong[:limit]
    cols = 10
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.78, rows * 1.08))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        ax.imshow(255 - images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{y_true[i]}→{y_pred[i]}", fontsize=8, loc="center",
                     pad=2, fontweight="normal", color=TEXT)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    save(fig, "errores.png")
