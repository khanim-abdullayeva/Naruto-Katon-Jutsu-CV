
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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


# Selected correctly classified Tiger images
sample_indices = [1461, 1518, 1533, 1539, 1541]

# Finger coordinates: (x1, x2, y1, y2)
# Keep your corrected coordinates for index 1533.
finger_regions = {
    1461: (52, 69, 24, 67),
    1518: (45, 65, 39, 76),
    1533: (48, 70, 38, 78), 
    1539: (68, 90, 40, 83),
    1541: (88, 109, 50, 90)
}

fig, axes = plt.subplots(1, 5, figsize = (20, 7))

for ax, index in zip(axes, sample_indices):

    image = images[index].permute(1, 2, 0).numpy()
    ax.imshow(image)

    x1, x2, y1, y2 = finger_regions[index]

    # Red: finger region
    finger_rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth = 2,
        edgecolor = "red",
        facecolor = "none"
    )

    # Blue: background region, same dimensions
    bg_x1 = 0
    bg_x2 = x2 - x1

    background_rect = patches.Rectangle(
        (bg_x1, y1),
        bg_x2,
        y2 - y1,
        linewidth = 2,
        edgecolor = "blue",
        facecolor = "none"
    )

    ax.add_patch(finger_rect)
    ax.add_patch(background_rect)

    ax.set_title(f"Index: {index}")
    ax.set_xticks(range(0, 129, 20))
    ax.set_yticks(range(0, 129, 20))
    ax.grid()

plt.tight_layout()
plt.show()

raise SystemExit

# Run occlusion analysis on all 5 images
print("FINGER-LEVEL OCCLUSION ANALYSIS")
print("=" * 55)

for index in sample_indices:

    input_image = images[index].unsqueeze(0)

    # Original prediction
    with torch.no_grad():
        outputs = model(input_image)
        probabilities = torch.softmax(outputs, dim=1)[0]

    original_prediction = outputs.argmax(dim=1).item()
    original_tiger_probability = probabilities[5].item()

    # Get image-specific finger coordinates
    x1, x2, y1, y2 = finger_regions[index]

    # Mask finger region
    masked_image = input_image.clone()

    masked_image[:, :, y1:y2, x1:x2] = 0.5

    # Prediction after occlusion
    with torch.no_grad():
        masked_outputs = model(masked_image)
        masked_probabilities = torch.softmax(masked_outputs, dim=1)[0]

    masked_prediction = masked_outputs.argmax(dim=1).item()
    masked_tiger_probability = masked_probabilities[5].item()

    # Display results
    print(f"\nImage index: {index}")
    print(f"Actual class: {class_names[labels[index].item()]}")

    print("\nBefore occlusion:")
    print(f"Predicted: {class_names[original_prediction]}")
    print(f"Tiger probability: {original_tiger_probability:.4f}")

    print("\nAfter occlusion:")
    print(f"Predicted: {class_names[masked_prediction]}")
    print(f"Tiger probability: {masked_tiger_probability:.4f}")

    print(
        f"\nTiger probability change: "
        f"{masked_tiger_probability - original_tiger_probability:+.4f}"
    )

    print("-" * 55)

