
import torch
from model import KatonCNN

class_names = ["snake", "ram", "monkey", "boar", "horse", "tiger", "other"]

# Load validation dataset
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

# Load trained model
model = KatonCNN()
model.load_state_dict(
    torch.load("katon_augmented_model.pth", weights_only = True)
)
model.eval()

# Find the first Other -> Tiger error
error_index = None

with torch.no_grad():
    for i in range(len(images)):
        outputs = model(images[i].unsqueeze(0))
        prediction = outputs.argmax(dim = 1).item()

        if labels[i].item() == 6 and prediction == 5:
            error_index = i
            break

if error_index is None:
    raise ValueError("No Other -> Tiger errors found.")

# Select the image
input_image = images[error_index].unsqueeze(0)

# Get original prediction probabilities
with torch.no_grad():
    outputs = model(input_image)
    probabilities = torch.softmax(outputs, dim = 1)[0]

print("Image index:", error_index)
print("Actual class: other")
print("Predicted class:", class_names[outputs.argmax(dim = 1).item()])
print("\nClass probabilities:")

for name, probability in zip(class_names, probabilities):
    print(f"{name}: {probability.item():.4f}")
