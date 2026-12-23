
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


# Load trained model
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


print("TIGER CLASSIFICATION")
print("=" * 50)

print("Correct Tiger predictions:", len(correct_tiger_indices))
print("Tiger → Ram errors:", len(misclassified_tiger_indices))


# Select 3 samples from each group
correct_samples = np.linspace(
    0,
    len(correct_tiger_indices) - 1,
    3,
    dtype = int
)

error_samples = np.linspace(
    0,
    len(misclassified_tiger_indices) - 1,
    3,
    dtype = int
)

correct_samples = [
    correct_tiger_indices[i] for i in correct_samples
]

error_samples = [
    misclassified_tiger_indices[i] for i in error_samples
]

print("\nSelected correct samples:", correct_samples)
print("Selected misclassified samples:", error_samples)


# Grad-CAM target layer
target_layer = model.features[8]

activations = {}
gradients = {}


def forward_hook(module, input, output):
    activations["value"] = output


def backward_hook(module, grad_input, grad_output):
    gradients["value"] = grad_output[0]


forward_handle = target_layer.register_forward_hook(forward_hook)

backward_handle = target_layer.register_full_backward_hook(backward_hook)


# Generate Grad-CAM
def generate_gradcam(image, class_idx):

    model.zero_grad()

    image = image.unsqueeze(0)

    output = model(image)

    score = output[0, class_idx]

    score.backward()

    activation = activations["value"]
    gradient = gradients["value"]

    weights = gradient.mean(
        dim = (2, 3),
        keepdim = True
    )

    cam = (weights * activation).sum(dim = 1, keepdim = True)

    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size = (128, 128),
        mode = "bilinear",
        align_corners = False
    )

    cam = cam.squeeze().detach().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    return cam


# Combine selected samples
selected_samples = correct_samples + error_samples


# Create figure
fig, axes = plt.subplots(
    6,
    3,
    figsize = (15, 32)
)

fig.suptitle(
    "KatonCNNv2 - Tiger Grad-CAM Analysis",
    fontsize = 16,
    y = 0.985
)

fig.subplots_adjust(
    hspace = 1.15,
    wspace = 0.1,
    top = 0.94,
    bottom = 0.03
)


for row, idx in enumerate(selected_samples):

    image = images[idx]

    with torch.no_grad():
        prediction = model(
            image.unsqueeze(0)
        ).argmax(dim = 1).item()

    actual_class = labels[idx].item()

    # Generate Grad-CAM for Tiger and Ram
    tiger_cam = generate_gradcam(
        image,
        class_idx = 5
    )

    ram_cam = generate_gradcam(
        image,
        class_idx = 1
    )

    original_image = image.permute(1, 2, 0).numpy()


    # Original image
    axes[row, 0].imshow(original_image)
    axes[row, 0].axis("off")

    axes[row, 0].text(
        0.5, -0.08,
        f"Index: {idx}\n"
        f"Actual: {class_names[actual_class]}\n"
        f"Predicted: {class_names[prediction]}",
        transform = axes[row, 0].transAxes,
        ha = "center",
        va = "top",
        fontsize = 10
    )


    # Tiger Grad-CAM
    axes[row, 1].imshow(original_image)

    axes[row, 1].imshow(
        tiger_cam,
        cmap = "jet",
        alpha = 0.5
    )

    axes[row, 1].axis("off")

    axes[row, 1].text(
        0.5, -0.08,
        "Tiger Grad-CAM",
        transform = axes[row, 1].transAxes,
        ha = "center",
        va = "top",
        fontsize = 10
    )


    # Ram Grad-CAM
    axes[row, 2].imshow(original_image)

    axes[row, 2].imshow(
        ram_cam,
        cmap = "jet",
        alpha = 0.5
    )

    axes[row, 2].axis("off")

    axes[row, 2].text(
        0.5, -0.08,
        "Ram Grad-CAM",
        transform = axes[row, 2].transAxes,
        ha = "center",
        va = "top",
        fontsize = 10
    )


plt.show()


# Remove hooks after all Grad-CAM calculations
forward_handle.remove()
backward_handle.remove()
