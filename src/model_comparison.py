import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from model import KatonCNNv2


# Original KatonCNN architecture
class OriginalKatonCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, padding=1
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(65536, 7)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


# Load validation dataset
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

validation_dataset = TensorDataset(
    validation_data["images"],
    validation_data["labels"]
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size = 16,
    shuffle = False
)


# Load models
baseline_model = OriginalKatonCNN()
baseline_model.load_state_dict(
    torch.load(
        "baseline_results/katon_augmented_model.pth",
        weights_only = True
    )
)

v2_model = KatonCNNv2()
v2_model.load_state_dict(
    torch.load(
        "katon_cnn_v2.pth",
        weights_only = True
    )
)


criterion = nn.CrossEntropyLoss()

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]


# Evaluation function
def evaluate_model(model, model_name):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():

        for images, labels in validation_loader:

            outputs = model(images)

            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim = 1)

            all_predictions.extend(predictions.numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average = "macro"
    )

    avg_loss = total_loss / len(validation_loader)

    print(f"\n{model_name}")
    print("=" * 50)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_predictions,
        target_names = class_names,
        zero_division = 0
    ))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_predictions))

    return accuracy, avg_loss, macro_f1


# Compare models
baseline_results = evaluate_model(
    baseline_model, "Original KatonCNN"
)

v2_results = evaluate_model(
    v2_model, "KatonCNNv2"
)


print("\nFINAL MODEL COMPARISON")
print("=" * 50)

print("Accuracy difference:",
      round(v2_results[0] - baseline_results[0], 4))

print("Loss difference:",
      round(v2_results[1] - baseline_results[1], 4))

print("Macro F1 difference:",
      round(v2_results[2] - baseline_results[2], 4))