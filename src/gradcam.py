
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from model import KatonCNN

class_names = ["snake", "ram", "monkey", "boar", "horse", "tiger", "other"]

# Load validation dataset
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only=True
)

images = validation_data["images"]
labels = validation_data["labels"]

# Load trained model
model = KatonCNN()
model.load_state_dict(
    torch.load("katon_augmented_model.pth", weights_only=True)
)
model.eval()

# Find the first Other -> Tiger error
error_index = None

with torch.no_grad():
    for i in range(0, len(images), 16):
        batch = images[i:i+16]
        outputs = model(batch)
        predictions = torch.argmax(outputs, dim = 1)

        for j, prediction in enumerate(predictions):
            actual_index = i + j

            if labels[actual_index].item() == 5 and prediction.item() == 0:
                error_index = actual_index
                break

        if error_index is not None:
            break

if error_index is None:
    raise ValueError("No Other -> Tiger errors found.")

print("Selected image index:", error_index)

# Select image
input_image = images[error_index].unsqueeze(0)

# Store activations and gradients
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

# Register hooks on convolutional layer
forward_handle = model.conv1.register_forward_hook(forward_hook)
backward_handle = model.conv1.register_full_backward_hook(backward_hook)

# Forward and backward pass
model.zero_grad()

outputs = model(input_image)
predicted_class = outputs.argmax(dim = 1).item()

score = outputs[0, predicted_class]
score.backward()

# Calculate Grad-CAM
weights = gradients.mean(dim = (2, 3), keepdim = True)

cam = (weights * activations).sum(dim = 1).squeeze()
cam = torch.relu(cam)

cam = cam.detach().numpy()
cam = cam / (cam.max() + 1e-8)

# Resize heatmap
heatmap = cv2.resize(cam, (128, 128))
heatmap = np.uint8(255 * heatmap)

heatmap_color = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)
heatmap_color = cv2.cvtColor(
    heatmap_color,
    cv2.COLOR_BGR2RGB
)

# Prepare original image and overlay
original = input_image.squeeze().permute(1, 2, 0).numpy()
original = np.uint8(original * 255)

overlay = cv2.addWeighted(
    original, 0.5,
    heatmap_color, 0.5,
    0
)

# Display results
plt.figure(figsize = (10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original: Tiger")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(overlay)
plt.title(f"Grad-CAM: Predicted {class_names[predicted_class]}")
plt.axis("off")

plt.tight_layout()
plt.show()

# Remove hooks
forward_handle.remove()
backward_handle.remove()
