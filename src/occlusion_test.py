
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
    torch.load("katon_augmented_model.pth", weights_only = True)
)
model.eval()


# Selected correctly classified Tiger images
sample_indices = [1461, 1518, 1533, 1539, 1541]

# Coordinates: (x1, x2, y1, y2)
finger_regions = {
    1461: (52, 69, 24, 67),
    1518: (45, 65, 39, 76),
    1533: (48, 70, 38, 78),
    1539: (68, 90, 40, 83),
    1541: (88, 109, 50, 90)
}


# Background regions: same dimensions as finger regions
background_regions = {}

for index, (x1, x2, y1, y2) in finger_regions.items():
    width = x2 - x1

    background_regions[index] = (
        0,
        width,
        y1,
        y2
    )


def analyze_occlusion(index, region, test_name):

    input_image = images[index].unsqueeze(0)

    # Original prediction
    with torch.no_grad():
        original_outputs = model(input_image)
        original_probabilities = torch.softmax(
            original_outputs, dim = 1
        )[0]

    original_prediction = original_outputs.argmax(dim = 1).item()
    original_tiger_probability = original_probabilities[5].item()

    # Mask selected region
    masked_image = input_image.clone()

    x1, x2, y1, y2 = region

    masked_image[:, :, y1:y2, x1:x2] = 0.5

    # Prediction after occlusion
    with torch.no_grad():
        masked_outputs = model(masked_image)
        masked_probabilities = torch.softmax(
            masked_outputs, dim = 1
        )[0]

    masked_prediction = masked_outputs.argmax(dim = 1).item()
    masked_tiger_probability = masked_probabilities[5].item()

    change = masked_tiger_probability - original_tiger_probability

    print(f"\nImage index: {index}")
    print(f"Actual class: {class_names[labels[index].item()]}")

    print(f"\n{test_name}")
    print("-" * 45)

    print(f"Original prediction: {class_names[original_prediction]}")
    print(f"Prediction after occlusion: {class_names[masked_prediction]}")

    print(f"Original Tiger probability: {original_tiger_probability:.4f}")
    print(f"After occlusion: {masked_tiger_probability:.4f}")
    print(f"Tiger probability change: {change:+.4f}")

    return change


# ==========================================
# 1. FINGER-LEVEL OCCLUSION ANALYSIS
# ==========================================

print("\nFINGER-LEVEL OCCLUSION ANALYSIS")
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
# 2. BACKGROUND OCCLUSION ANALYSIS
# ==========================================

print("\n\nBACKGROUND OCCLUSION ANALYSIS")
print("=" * 60)

background_changes = []

for index in sample_indices:

    change = analyze_occlusion(
        index,
        background_regions[index],
        "BACKGROUND OCCLUSION"
    )

    background_changes.append(change)


# ==========================================
# 3. COMPARISON
# ==========================================

print("\n\nFINGER vs BACKGROUND COMPARISON")
print("=" * 60)

print(
    f"{'Index':<12}"
    f"{'Finger change':<20}"
    f"{'Background change':<20}"
)

for i, index in enumerate(sample_indices):

    print(
        f"{index:<12}"
        f"{finger_changes[i]:<20.4f}"
        f"{background_changes[i]:<20.4f}"
    )

average_finger_change = sum(finger_changes) / len(finger_changes)
average_background_change = sum(background_changes) / len(background_changes)

print("\nAverage probability changes:")
print(f"Finger occlusion: {average_finger_change:+.4f}")
print(f"Background occlusion: {average_background_change:+.4f}")

print("\nAnalysis completed.")
