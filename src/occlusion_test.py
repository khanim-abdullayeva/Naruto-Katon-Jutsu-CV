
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
finger_regions = {
    1461: (52, 69, 24, 67),
    1518: (45, 65, 39, 76),
    1533: (48, 70, 38, 78),
    1539: (68, 90, 40, 83),
    1541: (88, 109, 50, 90)
}


# Display images with finger-region rectangles
fig, axes = plt.subplots(1, 5, figsize=(20, 7))

for ax, index in zip(axes, sample_indices):

    # Verify actual and predicted classes
    input_image = images[index].unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_image)
        prediction = outputs.argmax(dim=1).item()

    actual_class = labels[index].item()

    # Display image
    image = images[index].permute(1, 2, 0).numpy()
    ax.imshow(image)

    # Get coordinates
    x1, x2, y1, y2 = finger_regions[index]

    # Draw rectangle
    rectangle = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="red",
        facecolor="none"
    )

    ax.add_patch(rectangle)

    # Configure plot
    ax.set_xticks(range(0, 129, 20))
    ax.set_yticks(range(0, 129, 20))

    ax.grid()
    ax.set_xlabel("X coordinates")
    ax.set_ylabel("Y coordinates")

    ax.set_title(
        f"Index: {index}\n"
        f"Actual: {class_names[actual_class]}\n"
        f"Predicted: {class_names[prediction]}"
    )

plt.tight_layout()
plt.show()
