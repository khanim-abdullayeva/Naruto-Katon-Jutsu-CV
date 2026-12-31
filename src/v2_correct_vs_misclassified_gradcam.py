
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from model import KatonCNNv2


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = Path("data/validation_dataset.pt")
MODEL_PATH = Path("katon_cnn_v2.pth")

OUTPUT_DIR = Path("results") / "gradcam_analysis"
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

OUTPUT_PATH = (
    OUTPUT_DIR / "v2_correct_vs_misclassified_gradcam.png"
)

CLASS_NAMES = [
    "Snake",
    "Ram",
    "Monkey",
    "Boar",
    "Horse",
    "Tiger",
    "Other"
]

TIGER_CLASS = 5
RAM_CLASS = 1

# Previously selected samples from occlusion analysis
CORRECT_INDICES = [1554, 1638, 1579, 1600, 1550]

MISCLASSIFIED_INDICES = [1456, 1529, 1622, 1685, 1751]


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("Loading validation dataset...")

dataset = torch.load(
    DATA_PATH,
    map_location = DEVICE,
    weights_only=  False
)

images = dataset["images"]
labels = dataset["labels"]

print(f"Validation samples: {len(images)}")
print(f"Image shape: {images.shape}")


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

print("\nLoading KatonCNNv2...")

model = KatonCNNv2().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location = DEVICE,
    weights_only = True
)

# Support both a direct state_dict and a checkpoint dictionary
if "state_dict" in checkpoint:
    model.load_state_dict(checkpoint["state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully.")
print(f"Device: {DEVICE}")


# --------------------------------------------------
# 4. GRAD-CAM FUNCTION
# --------------------------------------------------

target_layer = model.features[8]

activations = []
gradients = []


def forward_hook(module, input, output):
    activations.clear()
    gradients.clear()

    activations.append(output)

    if output.requires_grad:
        output.register_hook(
            lambda grad: gradients.append(grad)
        )


hook_handle = target_layer.register_forward_hook(forward_hook)


def generate_gradcam(image_tensor, target_class):

    model.zero_grad(set_to_none = True)

    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Forward pass
    output = model(input_tensor)

    probabilities = torch.softmax(output, dim = 1)[0]

    # Backward pass for the selected class
    score = output[0, target_class]
    score.backward()

    activation = activations[0].detach()
    gradient = gradients[0].detach()

    # Average gradients spatially
    weights = gradient.mean(dim = (2, 3), keepdim = True)

    # Weighted sum of feature maps
    cam = (weights * activation).sum(dim = 1, keepdim = True)

    # ReLU
    cam = torch.relu(cam)

    # Resize CAM to original image dimensions
    cam = torch.nn.functional.interpolate(
        cam,
        size = (128, 128),
        mode = "bilinear",
        align_corners = False
    )

    cam = cam.squeeze().cpu().numpy()

    # Normalize CAM
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    return cam, probabilities.detach().cpu().numpy()


# --------------------------------------------------
# 5. PREPARE SAMPLES
# --------------------------------------------------

samples = []

for index in CORRECT_INDICES:
    samples.append({
        "index": index,
        "group": "Correct Tiger",
        "image": images[index],
        "true_label": labels[index].item()
    })

for index in MISCLASSIFIED_INDICES:
    samples.append({
        "index": index,
        "group": "Misclassified Tiger",
        "image": images[index],
        "true_label": labels[index].item()
    })


# --------------------------------------------------
# 6. GENERATE GRAD-CAM MAPS
# --------------------------------------------------

results = []

print("\nGenerating Grad-CAM maps...")

for sample in samples:

    index = sample["index"]
    image_tensor = sample["image"]
    true_label = sample["true_label"]

    # Get model prediction
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(DEVICE))
        probabilities = torch.softmax(output, dim = 1)[0]

        predicted_class = probabilities.argmax().item()
        predicted_probability = probabilities[predicted_class].item()

    # Generate Tiger Grad-CAM
    tiger_cam, _ = generate_gradcam(
        image_tensor,
        TIGER_CLASS
    )

    # Generate Ram Grad-CAM
    ram_cam, _ = generate_gradcam(
        image_tensor,
        RAM_CLASS
    )

    results.append({
        "index": index,
        "group": sample["group"],
        "image": image_tensor,
        "true_label": true_label,
        "predicted_class": predicted_class,
        "predicted_probability": predicted_probability,
        "tiger_cam": tiger_cam,
        "ram_cam": ram_cam
    })

    print(
        f"Index {index} | "
        f"Group: {sample['group']} | "
        f"True: {CLASS_NAMES[true_label]} | "
        f"Predicted: {CLASS_NAMES[predicted_class]} "
        f"({predicted_probability:.4f})"
    )


# --------------------------------------------------
# 7. VERIFY SAMPLE PREDICTIONS
# --------------------------------------------------

print("\n" + "=" * 65)
print("SAMPLE VERIFICATION")
print("=" * 65)

for result in results:

    expected_prediction = (
        TIGER_CLASS
        if result["group"] == "Correct Tiger"
        else RAM_CLASS
    )

    if result["predicted_class"] != expected_prediction:
        print(
            f"WARNING: Index {result['index']} "
            f"has unexpected prediction: "
            f"{CLASS_NAMES[result['predicted_class']]}"
        )

print("\nSample verification completed.")



# --------------------------------------------------
# 8. VISUALIZE COMPARISON
# --------------------------------------------------

fig, axes = plt.subplots(
    nrows = 10,
    ncols = 3,
    figsize = (13, 25)
)

for row, result in enumerate(results):

    image = result["image"].detach().cpu().numpy()
    image = np.transpose(image, (1, 2, 0))
    image = np.clip(image, 0, 1)

    index = result["index"]
    group = result["group"]

    predicted_name = CLASS_NAMES[result["predicted_class"]]
    predicted_probability = result["predicted_probability"]

    # Original image
    axes[row, 0].imshow(image)

    axes[row, 0].set_ylabel(
        f"{group}\nIndex: {index}\n"
        f"Prediction: {predicted_name}\n"
        f"Probability: {predicted_probability:.3f}",
        rotation = 0,
        labelpad = 75,
        fontsize = 8,
        va = "center"
    )

    # Tiger Grad-CAM
    axes[row, 1].imshow(image)
    axes[row, 1].imshow(
        result["tiger_cam"],
        cmap = "jet",
        alpha = 0.5
    )

    # Ram Grad-CAM
    axes[row, 2].imshow(image)
    axes[row, 2].imshow(
        result["ram_cam"],
        cmap = "jet",
        alpha = 0.5
    )

    for col in range(3):
        axes[row, col].axis("off")

# Column headings
column_titles = [
    "Original Images",
    "Tiger Grad-CAM",
    "Ram Grad-CAM"
]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(
        title,
        fontsize = 13,
        fontweight = "bold",
        pad = 15
    )

fig.suptitle(
    "Correct vs Misclassified Tiger - Grad-CAM Comparison",
    fontsize = 16,
    fontweight = "bold",
    y = 0.995
)

fig.subplots_adjust(
    left = 0.19,
    right = 0.98,
    top = 0.96,
    bottom = 0.02,
    hspace = 0.12,
    wspace = 0.05
)

plt.savefig(
    OUTPUT_PATH,
    dpi = 300,
    bbox_inches = "tight"
)

print("\n" + "=" * 65)
print(f"Grad-CAM comparison saved to: {OUTPUT_PATH}")
print("=" * 65)

plt.show()

# Remove hook
hook_handle.remove()
