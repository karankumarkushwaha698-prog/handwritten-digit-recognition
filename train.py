
import os
import json
import time
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import MLP, CNN


# =====================================
# 1. CONFIGURATION
# =====================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ARTIFACTS = "artifacts"

os.makedirs(ARTIFACTS, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", DEVICE)


# =====================================
# 2. DATA PREPROCESSING
# =====================================

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        (0.1307,),
        (0.3081,)
    )

])


# =====================================
# 3. LOAD MNIST DATASET
# =====================================

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# =====================================
# 4. DATA LOADERS
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# =====================================
# 5. TRAINING FUNCTION
# =====================================

def train_model(model, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Clear previous gradients
            optimizer.zero_grad(set_to_none=True)

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            # Vectorized predictions
            predictions = outputs.argmax(dim=1)

            running_loss += loss.item() * labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_accuracy = 100 * correct / total

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    training_time = time.perf_counter() - start_time

    return model, training_time


# =====================================
# 6. EVALUATION FUNCTION
# =====================================

def evaluate_model(model, model_name):

    model.eval()

    correct = 0
    total = 0

    all_images = []
    all_labels = []
    all_predictions = []

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            # Keep images on CPU for error analysis
            all_images.append(images.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_predictions.append(
                predictions.cpu().numpy()
            )

    accuracy = 100 * correct / total

    all_images = np.concatenate(all_images)
    all_labels = np.concatenate(all_labels)
    all_predictions = np.concatenate(all_predictions)

    # Boolean mask: O(N) vectorized operation
    wrong_mask = all_labels != all_predictions

    misclassified_images = all_images[wrong_mask]
    misclassified_labels = all_labels[wrong_mask]
    misclassified_predictions = all_predictions[wrong_mask]

    print(
        f"\n{model_name} Test Accuracy: "
        f"{accuracy:.2f}%"
    )

    print(
        f"Misclassified images: "
        f"{wrong_mask.sum()}"
    )

    return {
        "accuracy": accuracy,
        "images": misclassified_images,
        "labels": misclassified_labels,
        "predictions": misclassified_predictions
    }


# =====================================
# 7. INITIALIZE MODELS
# =====================================

models = {

    "MLP": MLP(),

    "CNN": CNN()

}


# =====================================
# 8. TRAIN + EVALUATE
# =====================================

results = {}

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)
    print("=" * 45)

    trained_model, training_time = train_model(
        model,
        name
    )

    evaluation = evaluate_model(
        trained_model,
        name
    )

    # Save model weights
    model_path = os.path.join(
        ARTIFACTS,
        f"{name.lower()}_model.pth"
    )

    torch.save(
        trained_model.cpu().state_dict(),
        model_path
    )

    # Store performance results
    results[name] = {

        "accuracy": evaluation["accuracy"],

        "training_time": training_time,

        "misclassified_count": int(
            len(evaluation["labels"])
        )

    }

    # Store error analysis data
    np.savez_compressed(

        os.path.join(
            ARTIFACTS,
            f"{name.lower()}_errors.npz"
        ),

        images=evaluation["images"],

        labels=evaluation["labels"],

        predictions=evaluation["predictions"]

    )

    # Restore model to selected device
    trained_model.to(DEVICE)

    print(
        f"{name} training completed in "
        f"{training_time:.2f} seconds"
    )


# =====================================
# 9. SAVE COMPARISON RESULTS
# =====================================

with open(
    os.path.join(ARTIFACTS, "comparison.json"),
    "w"
) as file:

    json.dump(results, file, indent=4)


# =====================================
# 10. FINAL COMPARISON
# =====================================

print("\n========== MODEL COMPARISON ==========")

for name, metrics in results.items():

    print(f"\nModel: {name}")

    print(
        "Accuracy:",
        round(metrics["accuracy"], 2),
        "%"
    )

    print(
        "Training Time:",
        round(metrics["training_time"], 2),
        "seconds"
    )

    print(
        "Misclassified:",
        metrics["misclassified_count"]
    )

print("\nTraining pipeline completed successfully!")
