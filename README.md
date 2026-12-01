# DL- Developing a Neural Network Classification Model using Transfer Learning

## AIM
To develop an image classification model using transfer learning with VGG19 architecture for the given dataset.

## Problem Statement and Dataset
Include the problem statement and Dataset


## Neural Network Model

<img width="987" height="792" alt="image" src="https://github.com/user-attachments/assets/f8147027-1aed-4e90-a5cd-dfc1edfd0e8a" />


## DESIGN STEPS
### STEP 1: 

Import required libraries and define image transforms.

### STEP 2: 

Load training and testing datasets using ImageFolder.

### STEP 3: 

Visualize sample images from the dataset.

### STEP 4: 

Load pre-trained VGG19, modify the final layer for binary classification, and freeze feature extractor layers.

### STEP 5: 

Define loss function (BCEWithLogitsLoss) and optimizer (Adam). Train the model and plot the loss curve.

### STEP 6: 

Evaluate the model with test accuracy, confusion matrix, classification report, and visualize predictions.


## PROGRAM

### Name: Punniyakotti M

### Register Number: 212224240122
```python

import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchsummary import summary
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from torch.utils.data import DataLoader
from torchvision import models, datasets
import seaborn as sns
from google.colab import files

# Upload ZIP dataset
uploaded = files.upload()

zip_path = next(
    (name for name in uploaded.keys() if name.lower().endswith('.zip')),
    None
)

if zip_path is None:
    raise ValueError("Please upload a ZIP dataset file.")

# Extract dataset
extract_path = "/content/chip_extracted"
os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Dataset extracted successfully!")

# Automatically locate train and test folders
dataset_path = None

for root, dirs, files_list in os.walk(extract_path):
    if "train" in dirs and "test" in dirs:
        dataset_path = root
        break

if dataset_path is None:
    raise FileNotFoundError("Could not find train and test folders.")

print("Dataset path:", dataset_path)

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load dataset
train_dataset = datasets.ImageFolder(
    root=os.path.join(dataset_path, "train"),
    transform=transform
)

test_dataset = datasets.ImageFolder(
    root=os.path.join(dataset_path, "test"),
    transform=transform
)

assert train_dataset.classes == test_dataset.classes, \
    "Training and testing classes must match."

print("Classes:", train_dataset.classes)

# Display sample images
def show_sample_images(dataset, num_images=5):
    num_images = min(num_images, len(dataset))
    fig, axes = plt.subplots(1, num_images, figsize=(12, 5))

    if num_images == 1:
        axes = [axes]

    for i in range(num_images):
        image, label = dataset[i]
        image = image.permute(1, 2, 0).numpy()

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        image = np.clip(image * std + mean, 0, 1)

        axes[i].imshow(image)
        axes[i].set_title(dataset.classes[label])
        axes[i].axis("off")

    plt.show()

show_sample_images(train_dataset)

print("Total training samples:", len(train_dataset))
print("Total testing samples:", len(test_dataset))

first_image, label = train_dataset[0]
print("First image shape:", first_image.shape)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

num_classes = len(train_dataset.classes)

print("Number of classes:", num_classes)
print("Class names:", train_dataset.classes)

# Load VGG19 model
model = models.vgg19(
    weights=models.VGG19_Weights.IMAGENET1K_V1
)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final classification layer
model.classifier[6] = nn.Linear(
    model.classifier[6].in_features,
    num_classes
)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier[6].parameters(),
    lr=0.001
)

# Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

print("Using device:", device)

# Model summary
summary(model, input_size=(3, 224, 224))

# Train model
def train_model(model, train_loader, test_loader, num_epochs=10):

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):

        model.train()
        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

        val_loss = val_loss / len(test_loader)
        val_losses.append(val_loss)

        print(
            f"Epoch [{epoch+1}/{num_epochs}], "
            f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}"
        )

    # Plot loss graph
    plt.figure(figsize=(8, 6))

    plt.plot(
        range(1, num_epochs + 1),
        train_losses,
        label="Train Loss",
        marker="o"
    )

    plt.plot(
        range(1, num_epochs + 1),
        val_losses,
        label="Validation Loss",
        marker="s"
    )

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.show()

# Start training
train_model(model, train_loader, test_loader, num_epochs=10)

# Test model and confusion matrix
def test_model(model, test_loader):

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)

    print("Test Accuracy:", round(accuracy, 4))
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=train_dataset.classes,
        yticklabels=train_dataset.classes
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

    # Classification Report
    print("Classification Report:")

    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=train_dataset.classes,
            zero_division=0
        )
    )

# Evaluate model
test_model(model, test_loader)

# Predict individual images
def predict_image(model, image_index, dataset):

    if image_index < 0 or image_index >= len(dataset):
        print("Invalid image index")
        return

    model.eval()

    image, label = dataset[image_index]

    with torch.no_grad():

        image_tensor = image.unsqueeze(0).to(device)
        output = model(image_tensor)

        predicted = torch.argmax(output, dim=1).item()

    class_names = dataset.classes

    # Denormalize image
    image_to_display = image.permute(1, 2, 0).numpy()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    image_to_display = np.clip(
        image_to_display * std + mean,
        0,
        1
    )

    plt.figure(figsize=(4, 4))
    plt.imshow(image_to_display)

    plt.title(
        f"Actual: {class_names[label]}\n"
        f"Predicted: {class_names[predicted]}"
    )

    plt.axis("off")
    plt.show()

    print(
        f"Actual: {class_names[label]}, "
        f"Predicted: {class_names[predicted]}"
    )

# Predict sample images
predict_image(model, 65, test_dataset)
predict_image(model, 25, test_dataset)

# Save trained model
torch.save(model.state_dict(), "/content/vgg19_chip_model.pth")

print("Model saved successfully!")

```

### OUTPUT
<img width="487" height="932" alt="image" src="https://github.com/user-attachments/assets/e1beaa58-950b-4586-8d35-8ea9c2ca749c" />
<img width="446" height="167" alt="image" src="https://github.com/user-attachments/assets/80a1810e-a0a7-4458-92b3-832fd5245b98" />



## Training Loss, Validation Loss Vs Iteration Plot
<img width="687" height="550" alt="image" src="https://github.com/user-attachments/assets/f57acdfb-4b7f-4f6f-a9f0-8ad0796c7492" />




## Confusion Matrix

<img width="627" height="517" alt="image" src="https://github.com/user-attachments/assets/f06a922f-2a09-4c6f-aa71-177169550c9d" />


## Classification Report

<img width="677" height="221" alt="image" src="https://github.com/user-attachments/assets/1ecd6187-dc3b-4539-8db1-aaea0d8952ef" />


### New Sample Data Prediction
<img width="358" height="831" alt="image" src="https://github.com/user-attachments/assets/bfe8d796-999c-4728-9f7b-44f150bdccfa" />



## RESULT

Thus the python program to develop an image classification model using transfer learning with VGG19 architecture is executed successfully.
