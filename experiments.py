"""
Experiments for the report: every network trained for the practical, with
the exact parameters needed to reproduce it.

Methodology
-----------
* Hyperparameters are tuned on a VALIDATION split: the network is trained
  on the first 50,000 training images and evaluated on the last 10,000
  training images. The test set is never used for any decision.
* The chosen configurations are then trained on all 60,000 training images
  and evaluated once on the 10,000 test images ("test" split).

Results are written to results/<name>.json (one file per experiment, so the
script can be stopped and resumed). Final models are saved to
results/models/<name>.npz together with their test-set probabilities.

Usage:
    python experiments.py --list
    python experiments.py <group or experiment name> [...]
    python experiments.py all
"""

import argparse
import json
import math
import os
import platform
import time

import numpy as np

from app.conv_layers import Conv2D, MaxPool2D
from app.dataset import augment, load_mnist
from app.layers import DenseLayer, Dropout, Flatten, Reshape
from app.neural_network import NeuralNetwork
from app.optimizer import SGD, Adam
from app.trainer import evaluate, train_epoch


RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS = os.path.join(RESULTS, "models")


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

def mlp(hidden=(), activation="relu", dropout=0.0):
    """Multilayer perceptron 784 -> hidden... -> 10 (softmax)."""
    layers, size = [], 784
    for units in hidden:
        layers.append(("dense", size, units, activation))
        if dropout:
            layers.append(("dropout", dropout))
        size = units
    layers.append(("dense", size, 10, "linear"))
    return layers


def cnn(c1=32, c2=64, hidden=256, dropout=0.5):
    """
    Convolutional network:
    28x28 -> conv5x5(c1) -> pool2 -> conv5x5(c2) -> pool2 -> dense(hidden)
          -> dropout -> dense(10, softmax)
    """
    return [
        ("reshape",),
        ("conv", 1, c1, 5), ("pool",),      # 28 -> 24 -> 12
        ("conv", c1, c2, 5), ("pool",),     # 12 -> 8 -> 4
        ("flatten",),
        ("dense", c2 * 4 * 4, hidden, "relu"),
        ("dropout", dropout),
        ("dense", hidden, 10, "linear"),
    ]


def build(architecture):
    model = NeuralNetwork()
    for spec in architecture:
        kind = spec[0]
        if kind == "dense":
            model.add(DenseLayer(spec[1], spec[2], activation=spec[3]))
        elif kind == "dropout":
            model.add(Dropout(spec[1]))
        elif kind == "conv":
            model.add(Conv2D(spec[1], spec[2], spec[3], activation="relu"))
        elif kind == "pool":
            model.add(MaxPool2D(2))
        elif kind == "reshape":
            model.add(Reshape((1, 28, 28)))
        elif kind == "flatten":
            model.add(Flatten())
    return model


def describe(model):
    """Human-readable topology, e.g. 'conv5x5(32) ReLU -> maxpool2 -> ...'."""
    parts = []
    for layer in model.layers:
        c = layer.config()
        if c["type"] == "dense":
            act = {"relu": "ReLU", "sigmoid": "sigmoid",
                   "linear": "softmax"}[c["activation"]]
            parts.append(f"dense({c['output_size']}) {act}")
        elif c["type"] == "conv":
            parts.append(f"conv{c['kernel_size']}x{c['kernel_size']}"
                         f"({c['out_channels']}) ReLU")
        elif c["type"] == "maxpool":
            parts.append("maxpool2x2")
        elif c["type"] == "dropout":
            parts.append(f"dropout({c['rate']})")
    return "784 -> " + " -> ".join(parts)


def count_parameters(model):
    return int(sum(v.size for l in model.layers
                   for v in l.parameters().values()))


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------

BASE_MLP = dict(
    architecture=mlp((256, 128)),
    optimizer=("sgd", 0.02, 0.9),      # (type, learning rate, momentum)
    weight_decay=0.0,
    schedule="cosine",
    epochs=20,
    batch_size=64,
    augment=True,
    seed=42,
    split="validation",
)


def variant(**changes):
    config = dict(BASE_MLP)
    config.update(changes)
    return config


BASE_CNN = dict(
    architecture=cnn(),
    optimizer=("sgd", 0.02, 0.9),
    weight_decay=0.0,
    schedule="cosine",
    epochs=12,
    batch_size=64,
    augment=True,
    seed=42,
    split="validation",
)


EXPERIMENTS = {
    # --- Reference networks from the assignment (fixed, not tuned) -------
    "ref_softmax": dict(
        group="reference",
        title="Red simple: entrada + capa softmax",
        architecture=mlp(()), optimizer=("sgd", 0.1, 0.0),
        weight_decay=0.0, schedule="constant", epochs=20, batch_size=64,
        augment=False, seed=42, split="test"),
    "ref_mlp_sigmoid": dict(
        group="reference",
        title="MLP con 256 unidades logísticas",
        architecture=mlp((256,), "sigmoid"), optimizer=("sgd", 0.1, 0.0),
        weight_decay=0.0, schedule="constant", epochs=30, batch_size=64,
        augment=False, seed=42, split="test"),
    "ref_initial": dict(
        group="reference",
        title="Versión inicial: MLP 128 ReLU, 5 épocas",
        architecture=mlp((128,)), optimizer=("sgd", 0.01, 0.0),
        weight_decay=0.0, schedule="constant", epochs=5, batch_size=64,
        augment=False, seed=42, split="test"),

    # --- MLP tuning on the validation split ------------------------------
    # Base configuration
    "mlp_base": dict(variant(), group="mlp", study="base",
                     title="Base: 256-128 ReLU, SGD+momento, lr 0,02"),
    # Learning rate
    **{f"mlp_lr_{lr}": dict(variant(optimizer=("sgd", lr, 0.9)),
                            group="mlp", study="lr", value=lr,
                            title=f"lr = {lr}")
       for lr in (0.005, 0.01, 0.05, 0.1)},
    # Optimizer
    "mlp_opt_sgd": dict(variant(optimizer=("sgd", 0.1, 0.0)),
                        group="mlp", study="optimizer", value="SGD",
                        title="SGD sin momento, lr 0,1"),
    "mlp_opt_adam": dict(variant(optimizer=("adam", 0.001, 0.0)),
                         group="mlp", study="optimizer", value="Adam",
                         title="Adam, lr 0,001"),
    "mlp_schedule_constant": dict(variant(schedule="constant"),
                                  group="mlp", study="schedule",
                                  value="constante",
                                  title="lr constante (sin decaimiento)"),
    # Architecture
    **{f"mlp_arch_{'-'.join(map(str, h))}": dict(
        variant(architecture=mlp(h)), group="mlp", study="architecture",
        value="-".join(map(str, h)), title=f"capas ocultas {h}")
       for h in [(128,), (256,), (512,), (512, 256), (1024, 512)]},
    "mlp_act_sigmoid": dict(variant(architecture=mlp((256, 128), "sigmoid"),
                                    optimizer=("sgd", 0.1, 0.9)),
                            group="mlp", study="activation", value="sigmoid",
                            title="256-128 sigmoid, lr 0,1"),
    # Regularisation
    "mlp_no_augment": dict(variant(augment=False), group="mlp",
                           study="augment", value="sin aumento",
                           title="sin aumento de datos"),
    "mlp_no_augment_wd": dict(variant(augment=False, weight_decay=5e-4),
                              group="mlp", study="augment",
                              value="sin aumento + L2",
                              title="sin aumento, L2 5e-4"),
    "mlp_dropout": dict(variant(architecture=mlp((256, 128), dropout=0.2)),
                        group="mlp", study="augment", value="aumento + dropout",
                        title="aumento + dropout 0,2"),
    # Training length and batch size
    **{f"mlp_epochs_{e}": dict(variant(epochs=e), group="mlp",
                               study="epochs", value=e, title=f"{e} épocas")
       for e in (10, 40)},
    **{f"mlp_batch_{b}": dict(variant(batch_size=b), group="mlp",
                              study="batch", value=b, title=f"lote {b}")
       for b in (32, 128)},

    # --- CNN on the validation split --------------------------------------
    "cnn_base": dict(BASE_CNN, group="cnn", study="base",
                     title="CNN 32-64, dropout 0,5, con aumento"),
    "cnn_no_augment": dict(BASE_CNN, augment=False, group="cnn",
                           study="augment", value="sin aumento",
                           title="CNN sin aumento de datos"),
}


# Best value of each individual study, combined (checked on validation too)
BEST_MLP = dict(
    architecture=mlp((512, 256)),
    optimizer=("sgd", 0.05, 0.9),
    batch_size=32,
    epochs=40,
)

EXPERIMENTS["mlp_combined"] = dict(
    variant(**BEST_MLP), group="combined", study="combined",
    title="Combinación: 512-256, lr 0,05, lote 32, 40 épocas")


def add_final_experiments():
    """Final models, trained on all 60,000 images and tested once."""
    EXPERIMENTS["final_mlp"] = dict(
        variant(**BEST_MLP, split="test"),
        group="final", title="MLP final 512-256 ReLU")
    for seed in (42, 7, 2024):
        EXPERIMENTS[f"final_cnn_seed{seed}"] = dict(
            BASE_CNN, seed=seed, split="test", group="final",
            title=f"CNN final (semilla {seed})")


add_final_experiments()


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

_DATA = {}


def data(split):
    if "all" not in _DATA:
        _DATA["all"] = load_mnist()
    x_train, y_train, x_test, y_test = _DATA["all"]
    if split == "validation":
        return (x_train[:, :50000], y_train[:, :50000],
                x_train[:, 50000:], y_train[:, 50000:])
    return x_train, y_train, x_test, y_test


def make_optimizer(config):
    kind, lr, momentum = config["optimizer"]
    if kind == "adam":
        return Adam(lr, weight_decay=config["weight_decay"])
    return SGD(lr, momentum=momentum, weight_decay=config["weight_decay"])


def run(name, force=False):
    path = os.path.join(RESULTS, f"{name}.json")
    if os.path.exists(path) and not force:
        print(f"[skip] {name} (already done)")
        return json.load(open(path, encoding="utf-8"))

    config = EXPERIMENTS[name]
    np.random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])

    x_train, y_train, x_eval, y_eval = data(config["split"])

    model = build(config["architecture"])
    optimizer = make_optimizer(config)
    model.optimizer = optimizer
    base_lr = optimizer.learning_rate
    epochs = config["epochs"]

    print(f"\n=== {name}: {describe(model)} "
          f"({count_parameters(model):,} parameters) ===")

    history = []
    start = time.perf_counter()

    for epoch in range(epochs):
        if config["schedule"] == "cosine":
            optimizer.learning_rate = base_lr * 0.5 * (
                1 + math.cos(math.pi * epoch / epochs))

        # Augmented data for every epoch except the last one
        use_augment = config["augment"] and epoch < epochs - 1
        x_epoch = augment(x_train, rng) if use_augment else x_train

        train_loss, train_acc = train_epoch(
            model, x_epoch, y_train, config["batch_size"])
        eval_loss, eval_acc = evaluate(model, x_eval, y_eval, 500)

        history.append(dict(
            epoch=epoch + 1, learning_rate=optimizer.learning_rate,
            train_loss=float(train_loss), train_error=float(1 - train_acc),
            eval_loss=float(eval_loss), eval_error=float(1 - eval_acc),
            elapsed=time.perf_counter() - start,
        ))
        print(f"  epoch {epoch + 1:2d}/{epochs}  lr {optimizer.learning_rate:.4f}"
              f"  train err {100 * (1 - train_acc):5.2f}%"
              f"  {config['split']} err {100 * (1 - eval_acc):5.2f}%"
              f"  ({history[-1]['elapsed']:.0f} s)")

    training_time = time.perf_counter() - start

    # Final error rates on the clean (non-augmented) data
    _, final_train_acc = evaluate(model, x_train, y_train, 500)
    _, final_eval_acc = evaluate(model, x_eval, y_eval, 500)

    result = dict(
        name=name,
        title=config.get("title", name),
        group=config.get("group"),
        study=config.get("study"),
        value=config.get("value"),
        split=config["split"],
        topology=describe(model),
        parameters=count_parameters(model),
        config={k: v for k, v in config.items()
                if k not in ("group", "study", "value", "title")},
        train_error=float(1 - final_train_acc),
        eval_error=float(1 - final_eval_acc),
        eval_errors=int(round((1 - final_eval_acc) * y_eval.shape[1])),
        training_time=training_time,
        history=history,
        machine=platform.processor(),
    )

    if config["split"] == "test":
        os.makedirs(MODELS, exist_ok=True)
        model.save(os.path.join(MODELS, f"{name}.npz"))
        np.save(os.path.join(MODELS, f"{name}_test_proba.npy"),
                model.predict_proba(x_eval).astype(np.float32))

    os.makedirs(RESULTS, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=1, ensure_ascii=False)

    print(f"  -> train error {100 * result['train_error']:.2f}%, "
          f"{config['split']} error {100 * result['eval_error']:.2f}% "
          f"({result['eval_errors']} errors), {training_time:.0f} s")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("targets", nargs="*",
                        help="experiment names, groups or 'all'")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="re-run experiments that already have results")
    args = parser.parse_args()

    if args.list or not args.targets:
        for name, config in EXPERIMENTS.items():
            done = os.path.exists(os.path.join(RESULTS, f"{name}.json"))
            print(f"{'x' if done else ' '} {config['group']:9s} {name:24s} "
                  f"{config.get('title', '')}")
        return

    names = []
    for target in args.targets:
        if target == "all":
            names += list(EXPERIMENTS)
        elif target in EXPERIMENTS:
            names.append(target)
        else:
            names += [n for n, c in EXPERIMENTS.items()
                      if c["group"] == target]

    for name in dict.fromkeys(names):
        run(name, force=args.force)


if __name__ == "__main__":
    main()
