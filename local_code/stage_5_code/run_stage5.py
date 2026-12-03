from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report
from Method_GCN import GCN
from dataset_loader import Dataset_Loader


def run_dataset(dataset_name, dataset_path):

    torch.manual_seed(42)

    #load dataset
    loader = Dataset_Loader(seed=42)
    loader.dataset_name = dataset_name
    loader.dataset_source_folder_path = dataset_path

    data = loader.load()

    #extract graph information
    X = data['graph']['X']
    y = data['graph']['y']
    A = data['graph']['utility']['A']

    #extract dataset partitions
    idx_train = data['train_test_val']['idx_train']
    idx_test = data['train_test_val']['idx_test']
    idx_val = data['train_test_val']['idx_val']

    #model dimensions
    input_dim = X.shape[1]
    hidden_dim = 64
    output_dim = len(torch.unique(y))

    #initialize model
    model = GCN(input_dim, hidden_dim, output_dim)

    #loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
        weight_decay=5e-4
    )

    #store training history
    train_losses = []
    train_accuracies = []
    val_accuracies = []

    epochs = 200

    #training
    for epoch in range(epochs):

        model.train()
        optimizer.zero_grad()

        output = model(X, A)

        loss = criterion(
            output[idx_train],
            y[idx_train]
        )

        loss.backward()
        optimizer.step()

        # evaluate training and validation accuracy
        model.eval()

        with torch.no_grad():

            output = model(X, A)
            predictions = output.argmax(dim=1)

            train_accuracy = (
                predictions[idx_train] == y[idx_train]
            ).float().mean().item()

            val_accuracy = (
                predictions[idx_val] == y[idx_val]
            ).float().mean().item()

        train_losses.append(loss.item())
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1:03d} | "
                f"Loss: {loss.item():.4f} | "
                f"Train Accuracy: {train_accuracy:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

    # final testing
    model.eval()

    with torch.no_grad():

        output = model(X, A)
        predictions = output.argmax(dim=1)

        test_accuracy = (
            predictions[idx_test] == y[idx_test]
        ).float().mean().item()

    print(f"\n===== {dataset_name.upper()} RESULTS =====")

    print("Training Accuracy:", train_accuracies[-1])
    print("Validation Accuracy:", val_accuracies[-1])
    print("Testing Accuracy:", test_accuracy)

    print(classification_report(
        y[idx_test].cpu().numpy(),
        predictions[idx_test].cpu().numpy(),
        zero_division=0,
        digits=4
    ))

    # training loss plot
    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{dataset_name} Training Loss")
    plt.grid()
    plt.savefig(f"{dataset_name}_loss.png")
    plt.close()

    # accuracy plot
    plt.figure()
    plt.plot(range(1, epochs + 1),
             train_accuracies, label="Training")
    plt.plot(range(1, epochs + 1),
             val_accuracies, label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{dataset_name} Accuracy")
    plt.legend()
    plt.grid()
    plt.savefig(f"{dataset_name}_accuracy.png")
    plt.close()

    # trained model
    torch.save(
        model.state_dict(),
        f"{dataset_name}_gcn.pth"
    )

if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[2]
    DATA = ROOT / "data" / "stage_5_data"

    run_dataset("cora", str(DATA / "cora"))
#to run the other datasets:
    # run_dataset("citeseer", str(DATA / "citeseer"))
    # run_dataset("pubmed", str(DATA / "pubmed"))

    # Uncomment after Cora runs successfully

    # run_dataset(
    #     "citeseer",
    #     "data/stage_5_data/citeseer"
    # )

    # run_dataset(
    #     "pubmed",
    #     "data/stage_5_data/pubmed"
    # )
