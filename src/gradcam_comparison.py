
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
    weights_only=True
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


def generate_gradcam(input_image, target_class):

    activations = {}
    gradients = {}

    def forward_hook(module, input, output):
        activations["value"] = output

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    # Register hooks
    forward_handle = model.conv1.register_forward_hook(
        forward_hook
    )

    backward_handle = model.conv1.register_full_backward_hook(
        backward_hook
    )

    model.zero_grad(set_to_none = True)

    outputs = model(input_image)

    score = outputs[0, target_class]
    score.backward()

    # Calculate Grad-CAM
    weights = gradients["value"].mean(
        dim = (2, 3),
        keepdim = True
    )

    cam = (
        weights * activations["value"]
    ).sum(dim = 1).squeeze()

    cam = torch.relu(cam)

    cam = cam.detach().numpy()
    cam = cam / (cam.max() + 1e-8)

    # Remove hooks
    forward_handle.remove()
    backward_handle.remove()

    return cam


def create_overlay(input_image, cam):

    original = (
        input_image.squeeze()
        .permute(1, 2, 0)
        .numpy()
    )

    original = np.uint8(original * 255)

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

    overlay = cv2.addWeighted(
        original, 0.5,
        heatmap_color, 0.5,
        0
    )

    return original, overlay


for index in sample_indices:

    input_image = images[index].unsqueeze(0)

    actual_class = labels[index].item()

    if actual_class != 5:
        print(f"Skipping image {index}: not Tiger.")
        continue

    # Check model prediction
    with torch.no_grad():
        outputs = model(input_image)
        prediction = outputs.argmax(dim = 1).item()

    if prediction != 0:
        print(f"Skipping image {index}: not predicted as Snake.")
        continue

    # Generate class-specific Grad-CAM
    snake_cam = generate_gradcam(input_image, 0)
    tiger_cam = generate_gradcam(input_image, 5)

    # Create overlays
    original, snake_overlay = create_overlay(
        input_image, snake_cam
    )

    _, tiger_overlay = create_overlay(
        input_image, tiger_cam
    )

    # Display comparison
    fig, axes = plt.subplots(1, 3, figsize = (15, 5))

    axes[0].imshow(original)
    axes[0].set_title("Original: Tiger")
    axes[0].axis("off")

    axes[1].imshow(snake_overlay)
    axes[1].set_title("Snake Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(tiger_overlay)
    axes[2].set_title("Tiger Grad-CAM")
    axes[2].axis("off")

    fig.suptitle(
        f"Image {index} | Predicted: Snake",
        fontsize = 14
    )

    plt.tight_layout()
    plt.show()
