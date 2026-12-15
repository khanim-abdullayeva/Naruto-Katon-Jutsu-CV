
import torch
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
        weights_only = True
    )
)

model.eval()


# Selected misclassified Tiger images
sample_indices = [1456, 1529, 1622, 1685, 1751]


# Coordinates: (x1, x2, y1, y2)

# Finger regions
finger_regions = {
    1456: (66, 81, 48, 79),
    1529: (61, 79, 54, 94),
    1622: (54, 70, 38, 73),
    1685: (75, 92, 29, 57),
    1751: (55, 70, 26, 64)
}


def analyze_occlusion(index, region, test_name):

    input_image = images[index].unsqueeze(0)

    # Original prediction
    with torch.no_grad():

        original_outputs = model(input_image)

        original_probabilities = torch.softmax(
            original_outputs,
            dim = 1
        )[0]

    original_prediction = original_outputs.argmax(dim = 1).item()

    original_tiger_probability = original_probabilities[5].item()

    # Mask selected region.
    masked_image = input_image.clone()

    x1, x2, y1, y2 = region

    masked_image[:, :, y1:y2, x1:x2] = 0.5

    # Prediction after occlusion.
    with torch.no_grad():

        masked_outputs = model(masked_image)

        masked_probabilities = torch.softmax(
            masked_outputs,
            dim = 1
        )[0]

    masked_prediction = masked_outputs.argmax(dim = 1).item()

    masked_tiger_probability = masked_probabilities[5].item()

    change = (
        masked_tiger_probability -
        original_tiger_probability
    )

    print(f"\nImage index: {index}")
    print(f"Actual class: {class_names[labels[index].item()]}")
    print(f"\n{test_name}")
    print("-" * 45)

    print(
        f"Original prediction: "
        f"{class_names[original_prediction]}"
    )

    print(
        f"Prediction after occlusion: "
        f"{class_names[masked_prediction]}"
    )

    print(
        f"Original Tiger probability: "
        f"{original_tiger_probability:.4f}"
    )

    print(
        f"After occlusion: "
        f"{masked_tiger_probability:.4f}"
    )

    print(f"Tiger probability change: {change:+.4f}")

    return change


# ==========================================
# FINGER OCCLUSION
# ==========================================

print("\nTIGER → SNAKE: FINGER OCCLUSION ANALYSIS")
print("=" * 60)

finger_changes = []

for index in sample_indices:

    change = analyze_occlusion(
        index,
        finger_regions[index],
        "FINGER OCCLUSION"
    )

    finger_changes.append(change)


# ==========================================
# FINAL RESULTS
# ==========================================

average_finger = sum(finger_changes) / len(finger_changes)

print("\n\nFINAL FINGER OCCLUSION RESULTS")
print("=" * 60)

print(f"Average Tiger probability change: {average_finger:+.4f}")

print("\nAnalysis completed.")
