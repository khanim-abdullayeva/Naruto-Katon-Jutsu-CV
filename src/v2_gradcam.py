import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from model import KatonCNNv2

# Load validation dataset
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

# Load V2 model
model = KatonCNNv2()

model.load_state_dict(
    torch.load("katon_cnn_v2.pth", weights_only = True)
)

model.eval()

# Find correctly and incorrectly classified Tiger images
correct_tiger_indices = []
misclassified_tiger_indices = []

with torch.no_grad():
    for i in range(len(images)):
        output = model(images[i].unsqueeze(0))
        prediction = output.argmax(dim = 1).item()

        if labels[i].item() == 5:
            if prediction == 5:
                correct_tiger_indices.append(i)
            elif prediction == 1:
                misclassified_tiger_indices.append(i)

print("Correct Tiger:", len(correct_tiger_indices))
print("Tiger → Ram:", len(misclassified_tiger_indices))

correct_samples = np.linspace(
    0, len(correct_tiger_indices) - 1, 3, dtype = int
)

error_samples = np.linspace(
    0, len(misclassified_tiger_indices) - 1, 3, dtype = int
)

correct_samples = [
    correct_tiger_indices[i] for i in correct_samples
]

error_samples = [
    misclassified_tiger_indices[i] for i in error_samples
]

print("Correct samples:", correct_samples)
print("Error samples:", error_samples)

# Target layer: last convolutional layer
target_layer = model.features[8]

print("Target layer:", target_layer)

# Store activations and gradients
activations = {}
gradients = {}

def forward_hook(module, input, output):
    activations["value"] = output

def backward_hook(module, grad_input, grad_output):
    gradients["value"] = grad_output[0]


# Register hooks
forward_handle = target_layer.register_forward_hook(forward_hook)

backward_handle = target_layer.register_full_backward_hook(
    backward_hook
)

def generate_gradcam(image, class_idx):

    model.zero_grad()

    image = image.unsqueeze(0)

    output = model(image)

    score = output[0, class_idx]
    score.backward()

    # Get activations and gradients
    activation = activations["value"]
    gradient = gradients["value"]

    # Calculate channel weights
    weights = gradient.mean(dim = (2, 3), keepdim = True)

    # Generate CAM
    cam = (weights * activation).sum(dim = 1, keepdim = True)
    cam = F.relu(cam)

    # Resize CAM to original image size
    cam = F.interpolate(
        cam,
        size=(128, 128),
        mode = "bilinear",
        align_corners = False
    )

    # Normalize
    cam = cam.squeeze().detach().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    return cam

# Test image: correctly classified Tiger
test_index = 1477

image = images[test_index]

with torch.no_grad():
    prediction = model(image.unsqueeze(0)).argmax(dim = 1).item()

actual_class = labels[test_index].item()

print("Actual:", class_names[actual_class])
print("Predicted:", class_names[prediction])

# Generate class-specific Grad-CAM
tiger_cam = generate_gradcam(image, class_idx = 5)
ram_cam = generate_gradcam(image, class_idx = 1)

print("Tiger CAM shape:", tiger_cam.shape)
print("Ram CAM shape:", ram_cam.shape)

# Original image
original_image = image.permute(1, 2, 0).numpy()

# Plot results
fig, axes = plt.subplots(1, 3, figsize = (15, 5))

axes[0].imshow(original_image)
axes[0].set_title(
    f"Actual: {class_names[actual_class]}\n"
    f"Predicted: {class_names[prediction]}"
)

axes[1].imshow(original_image)
axes[1].imshow(tiger_cam, cmap = "jet", alpha = 0.5)
axes[1].set_title("Tiger Grad-CAM")

axes[2].imshow(original_image)
axes[2].imshow(ram_cam, cmap = "jet", alpha = 0.5)
axes[2].set_title("Ram Grad-CAM")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# Remove hooks
forward_handle.remove()
backward_handle.remove()