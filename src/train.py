import torch
import os
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn as nn
import torch.optim as optim
from model import KatonCNN
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms

class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, label

train_augmentation = transforms.Compose([
    transforms.RandomRotation(
        degrees = 8,
        fill = 0.9
    ),
    transforms.ColorJitter(
        brightness = 0.15,
        contrast = 0.15
    ),
    transforms.RandomAffine(
        degrees = 0,
        translate = (0.04, 0.04),
        fill = 0.9
    )
])

model = KatonCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

# Load datasets
train_data = torch.load(
    os.path.join("data", "train_dataset.pt"),
    weights_only = True
)

validation_data = torch.load(
    os.path.join("data", "validation_dataset.pt"),
    weights_only = True
)

train_dataset = AugmentedDataset(
    train_data["images"],
    train_data["labels"],
    transform = train_augmentation
)


validation_dataset = TensorDataset(
    validation_data["images"],
    validation_data["labels"]
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size = 16,
    shuffle = True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size = 16,
    shuffle = False
)


num_epochs = 10

for epoch in range(num_epochs):

    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for batch_images, batch_labels in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_images)

        loss = criterion(outputs, batch_labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim = 1)

        correct_predictions += (predictions == batch_labels).sum().item()
        total_predictions += batch_labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = correct_predictions / total_predictions

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Training Loss: {epoch_loss:.4f} "
        f"Training Accuracy: {epoch_accuracy:.4f}"
    )


    # Validation
    model.eval()

    validation_loss = 0.0
    validation_correct = 0
    validation_total = 0

    with torch.no_grad():

        for batch_images, batch_labels in validation_loader:

            outputs = model(batch_images)

            loss = criterion(outputs, batch_labels)

            validation_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            validation_correct += (predictions == batch_labels).sum().item()
            validation_total += batch_labels.size(0)

    epoch_validation_loss = validation_loss / len(validation_loader)
    epoch_validation_accuracy = validation_correct / validation_total

    print(
        f"Validation Loss: {epoch_validation_loss:.4f} "
        f"Validation Accuracy: {epoch_validation_accuracy:.4f}"
    )

# Final validation evaluation
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch_images, batch_labels in validation_loader:

        outputs = model(batch_images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.numpy())
        all_labels.extend(batch_labels.numpy())

# Confusion Matrix
cm = confusion_matrix(all_labels, all_predictions)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

print(classification_report(
    all_labels,
    all_predictions,
    target_names = class_names,
    zero_division = 0
))

torch.save(
    model.state_dict(),
    "katon_augmented_model.pth"
)

print("Model saved successfully!")