import torch
import numpy as np
import matplotlib.pyplot as plt

from model import KatonCNNv2
from torch.utils.data import TensorDataset, DataLoader

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

# Load validation data
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

# Load V2 model
model = KatonCNNv2()
model.load_state_dict(
    torch.load("katon_cnn_v2.pth", weights_only = True)
)

model.eval()

# Find Tiger → Ram errors
tiger_to_ram_indices = []

correct_tiger_indices = []

with torch.no_grad():
    for i in range(len(images)):
        output = model(images[i].unsqueeze(0))
        prediction = torch.argmax(output, dim = 1).item()

        if labels[i].item() == 5 and prediction == 5:
            correct_tiger_indices.append(i)

print("Correct Tiger predictions:", len(correct_tiger_indices))
print("First 10 indices:", correct_tiger_indices[:10])

with torch.no_grad():
    for i in range(len(images)):
        output = model(images[i].unsqueeze(0))
        prediction = torch.argmax(output, dim = 1).item()

        if labels[i].item() == 5 and prediction == 1:
            tiger_to_ram_indices.append(i)

print("Tiger → Ram errors:", len(tiger_to_ram_indices))
print("First 10 indices:", tiger_to_ram_indices[:10])

plt.figure(figsize = (15, 6))

sample_positions = np.linspace(
    0, len(tiger_to_ram_indices) - 1, 10, dtype = int
)

for i, pos in enumerate(sample_positions):
    idx = tiger_to_ram_indices[pos]
    image = images[idx].permute(1, 2, 0).numpy()

    plt.subplot(2, 5, i + 1)
    plt.imshow(image)
    plt.title(f"Index: {idx}\nActual: Tiger → Ram")
    plt.axis("off")

plt.tight_layout()
plt.show()

sample_positions = np.linspace(
    0, len(correct_tiger_indices) - 1, 10, dtype = int
)

plt.figure(figsize = (15, 6))

for i, pos in enumerate(sample_positions):
    idx = correct_tiger_indices[pos]

    image = images[idx].permute(1, 2, 0).numpy()

    plt.subplot(2, 5, i + 1)
    plt.imshow(image)
    plt.title(f"Index: {idx}\nCorrect: Tiger")
    plt.axis("off")

plt.tight_layout()
plt.show()