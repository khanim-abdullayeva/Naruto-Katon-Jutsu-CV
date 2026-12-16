
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from model import KatonCNN

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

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
    torch.load(
        "katon_augmented_model.pth",
        map_location = "cpu",
        weights_only = True
    )
)

model.eval()

# Selected Tiger -> Snake samples
sample_indices = [1456, 1529, 1622, 1685, 1751]

for error_index in sample_indices:

    input_image = images[error_index].unsqueeze(0)

    actual_class = labels[error_index].item()

    with torch.no_grad():
        original_outputs = model(input_image)
        predicted_class = original_outputs.argmax(dim = 1).item()

    if actual_class != 5 or predicted_class != 0:
        print(f"Skipping image {error_index}: unexpected class.")
        continue

    print(f"\nImage index: {error_index}")
    print(f"Actual: {class_names[actual_class]}")
    print(f"Predicted: {class_names[predicted_class]}")

    activations = None
    gradients = None

    def forward_hook(module, input, output):
        global activations
        activations = output

    def backward_hook(module, grad_input, grad_output):
        global gradients
        gradients = grad_output[0]

    # Register hooks
    forward_handle = model.conv1.register_forward_hook(
        forward_hook
    )

    backward_handle = model.conv1.register_full_backward_hook(
        backward_hook
    )

    # Forward and backward pass
    model.zero_grad()

    outputs = model(input_image)

    score = outputs[0, predicted_class]
    score.backward()

    # Calculate Grad-CAM
    weights = gradients.mean(
        dim = (2, 3),
        keepdim = True
    )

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

    # Prepare original image
    original = input_image.squeeze().permute(1, 2, 0).numpy()
    original = np.uint8(original * 255)

    # Overlay
    overlay = cv2.addWeighted(
        original, 0.5,
        heatmap_color, 0.5,
        0
    )

    # Display
    plt.figure(figsize = (10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title(f"Original: Tiger ({error_index})")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title("Grad-CAM: Predicted Snake")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Remove hooks
    forward_handle.remove()
    backward_handle.remove()
