from pathlib import Path
import copy
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from local_code.stage_5_code.Method_GCN import GCN
from local_code.stage_5_code.dataset_loader import Dataset_Loader


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_features(features):
    """Row-normalize node feature vectors, as in the GCN paper."""
    row_sum = features.sum(dim=1, keepdim=True)
    return features / row_sum.clamp(min=1e-12)


def calculate_accuracy(logits, labels, indices):
    predictions = logits[indices].argmax(dim=1)
    return (predictions == labels[indices]).float().mean().item()


def train_and_evaluate(
    dataset_name,
    dataset_root,
    output_root,
    seed=42,
    hidden_dim=16,
    learning_rate=0.01,
    weight_decay=5e-4,
    max_epochs=200,
    patience=10,
):
    """Train one dataset, select by validation loss, and test once."""
    set_seed(seed)

    dataset_path = Path(dataset_root) / dataset_name
    for required_file in ("node", "link"):
        if not (dataset_path / required_file).is_file():
            raise FileNotFoundError(
                f"Missing {required_file} file for {dataset_name}: "
                f"{dataset_path / required_file}"
            )

    # Use the group's current loader and its predefined random split.
    loader = Dataset_Loader(seed=seed, dName=dataset_name)
    loader.dataset_source_folder_path = str(dataset_path)
    loaded = loader.load()

    graph = loaded["graph"]
    split = loaded["train_test_val"]

    X = normalize_features(graph["X"].float())
    y = graph["y"].long()
    # Loader already adds self-loops and symmetrically normalizes adjacency.
    A = graph["utility"]["A"].coalesce()

    idx_train = split["idx_train"]
    idx_val = split["idx_val"]
    idx_test = split["idx_test"]

    num_classes = int(torch.unique(y).numel())

    # Method_GCN.py defines dropout=0.5 inside GCN.forward().
    model = GCN(
        input_dim=X.shape[1],
        hidden_dim=hidden_dim,
        output_dim=num_classes,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(X, A)
        loss = criterion(logits[idx_train], y[idx_train])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(X, A)
            train_loss = criterion(
                eval_logits[idx_train], y[idx_train]
            ).item()
            val_loss = criterion(
                eval_logits[idx_val], y[idx_val]
            ).item()
            train_acc = calculate_accuracy(eval_logits, y, idx_train)
            val_acc = calculate_accuracy(eval_logits, y, idx_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"{dataset_name.upper()} | Epoch {epoch:03d}/{max_epochs} "
                f"| train loss {train_loss:.4f} "
                f"| val loss {val_loss:.4f} "
                f"| train acc {train_acc:.4f} "
                f"| val acc {val_acc:.4f}"
            )

        if epochs_without_improvement >= patience:
            print(
                f"{dataset_name.upper()}: early stopping at epoch {epoch}"
            )
            break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint produced for {dataset_name}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(X, A)
        y_pred = test_logits[idx_test].argmax(dim=1).cpu().numpy()

    y_true = y[idx_test].cpu().numpy()
    test_accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, digits=4, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred)

    output_dir = Path(output_root) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_axis = range(1, len(history["train_loss"]) + 1)

    # Loss learning curve.
    plt.figure(figsize=(8, 5))
    plt.plot(epoch_axis, history["train_loss"], label="Training Loss")
    plt.plot(epoch_axis, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"{dataset_name.capitalize()} GCN - Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset_name}_loss_curve.png", dpi=300)
    plt.close()

    # Accuracy learning curve.
    plt.figure(figsize=(8, 5))
    plt.plot(
        epoch_axis, history["train_accuracy"], label="Training Accuracy"
    )
    plt.plot(
        epoch_axis, history["val_accuracy"], label="Validation Accuracy"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{dataset_name.capitalize()} GCN - Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset_name}_accuracy_curve.png", dpi=300)
    plt.close()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X.shape[1],
            "hidden_dim": hidden_dim,
            "output_dim": num_classes,
            "best_epoch": best_epoch,
            "seed": seed,
        },
        output_dir / f"{dataset_name}_gcn_best.pth",
    )

    metrics = {
        "dataset": dataset_name,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "test_accuracy": test_accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "training_nodes": len(idx_train),
        "validation_nodes": len(idx_val),
        "testing_nodes": len(idx_test),
    }

    with open(
        output_dir / f"{dataset_name}_test_results.txt",
        "w",
        encoding="utf-8",
    ) as result_file:
        for key, value in metrics.items():
            result_file.write(f"{key}: {value}\n")
        result_file.write("\nClassification report:\n")
        result_file.write(report)
        result_file.write("\nConfusion matrix:\n")
        result_file.write(np.array2string(matrix))

    print(f"\n{dataset_name.upper()} TEST RESULTS")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Saved outputs to: {output_dir}\n")

    return metrics
