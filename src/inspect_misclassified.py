
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from model import KatonCNN

# Class labels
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
        weights_only = True
    )
)

model.eval()

# Make predictions
all_predictions = []

with torch.no_grad():

    for i in range(0, len(images), 16):

        batch_images = images[i:i + 16]

        outputs = model(batch_images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.tolist())


# Display selected misclassified images
def show_errors(true_class, predicted_class, title):

    error_indices = [
        i for i in range(len(labels))
        if labels[i].item() == true_class
        and all_predictions[i] == predicted_class
    ]

    print(f"\n{title}: {len(error_indices)} images")

    if len(error_indices) == 0:
        print("No matching errors found.")
        return

    # Select 5 samples spread across all errors
    if len(error_indices) <= 5:
        selected_indices = error_indices
    else:
        positions = [
            round(i * (len(error_indices) - 1) / 4)
            for i in range(5)
        ]

        selected_indices = [
            error_indices[position]
            for position in positions
        ]

    print("Selected indices:", selected_indices)

    # Display images
    fig, axes = plt.subplots(1, 5, figsize = (16, 4))

    for ax, index in zip(axes.flat, selected_indices):

        image = images[index].permute(1, 2, 0)

        ax.imshow(image.numpy())

        ax.set_title(
            f"Index: {index}\n"
            f"True: {class_names[true_class]}\n"
            f"Predicted: {class_names[predicted_class]}"
        )

        ax.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# Analyze important confusion patterns
show_errors(6, 5, "Other predicted as Tiger")
show_errors(6, 0, "Other predicted as Snake")
show_errors(5, 0, "Tiger predicted as Snake")

def show_image_with_grid(index):

    image = images[index].permute(1, 2, 0)

    fig, ax = plt.subplots(figsize = (8, 8))

    ax.imshow(image.numpy())

    ax.set_xticks(range(0, 129, 10))
    ax.set_yticks(range(0, 129, 10))

    ax.grid(
        True,
        color = "yellow",
        linewidth = 0.5,
        alpha = 0.7
    )

    ax.set_xlim(0, 127)
    ax.set_ylim(127, 0)

    ax.set_title(f"Index: {index}")

    plt.show()


# Display Tiger -> Snake samples
for index in [1456, 1529, 1622, 1685, 1751]:
    show_image_with_grid(index)


finger_regions = {
    1456: (66, 81, 48, 79),
    1529: (61, 79, 54, 94),
    1622: (54, 70, 38, 73),
    1685: (75, 92, 29, 57),
    1751: (55, 70, 26, 64)
}

def show_finger_regions(index):

    image = images[index].permute(1, 2, 0)

    x1, x2, y1, y2 = finger_regions[index]

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(image.numpy())

    rectangle = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="red",
        facecolor="none"
    )

    ax.add_patch(rectangle)

    ax.set_title(f"Index: {index} - Finger Region")

    ax.set_xlim(0, 127)
    ax.set_ylim(127, 0)

    plt.show()


for index in finger_regions:
    show_finger_regions(index)

