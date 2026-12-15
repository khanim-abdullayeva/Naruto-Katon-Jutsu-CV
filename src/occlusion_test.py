
import torch
from model import KatonCNN

# Class labels
class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

TIGER_IDX = 5

# ==========================================
# 1. LOAD VALIDATION DATASET
# ==========================================

validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = KatonCNN()

model.load_state_dict(
    torch.load(
        "katon_augmented_model.pth",
        weights_only = True
    )
)

model.eval()

# ==========================================
# 3. SELECT TIGER -> SNAKE SAMPLES
# ==========================================

sample_indices = [
    1456, 1529, 1622, 1685, 1751
]

# Coordinates: (x1, x2, y1, y2)

# Finger regions
finger_regions = {
    1456: (66, 81, 48, 79),
    1529: (61, 79, 54, 94),
    1622: (54, 70, 38, 73),
    1685: (75, 92, 29, 57),
    1751: (55, 70, 26, 64)
}

# Background regions
background_regions = {
    1456: (0, 12, 48, 79),
    1529: (0, 12, 54, 94),
    1622: (0, 12, 38, 73),
    1685: (0, 12, 29, 57),
    1751: (0, 12, 26, 64)
}

# ==========================================
# 4. VALIDATE SELECTED SAMPLES
# ==========================================

print("DATASET CHECK")
print("=" * 60)

for index in sample_indices:

    actual_class = labels[index].item()

    print(
        f"Index: {index} | "
        f"Actual class: {class_names[actual_class]}"
    )

    if actual_class != TIGER_IDX:
        raise ValueError(
            f"Image {index} is not a Tiger sample!"
        )

# ==========================================
# 5. OCCLUSION ANALYSIS FUNCTION
# ==========================================

def analyze_occlusion(index, region, test_name):

    input_image = images[index].unsqueeze(0)

    # Original prediction
    with torch.no_grad():

        original_outputs = model(input_image)

        original_probabilities = torch.softmax(
            original_outputs,
            dim = 1
        )[0]

    original_prediction = (
        original_outputs.argmax(dim = 1).item()
    )

    original_tiger_probability = (
        original_probabilities[TIGER_IDX].item()
    )

    # Mask selected region
    masked_image = input_image.clone()

    x1, x2, y1, y2 = region

    masked_image[:, :, y1:y2, x1:x2] = 0.5

    # Prediction after occlusion
    with torch.no_grad():

        masked_outputs = model(masked_image)

        masked_probabilities = torch.softmax(
            masked_outputs,
            dim=1
        )[0]

    masked_prediction = (
        masked_outputs.argmax(dim = 1).item()
    )

    masked_tiger_probability = (
        masked_probabilities[TIGER_IDX].item()
    )

    # Calculate probability change
    change = (
        masked_tiger_probability -
        original_tiger_probability
    )

    # Print results
    print(f"\nImage index: {index}")

    print(
        f"Actual class: "
        f"{class_names[labels[index].item()]}"
    )

    print(f"\n{test_name}")
    print("-" * 50)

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
# 6. FINGER OCCLUSION ANALYSIS
# ==========================================

print("\n\nFINGER OCCLUSION ANALYSIS")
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
# 7. BACKGROUND OCCLUSION ANALYSIS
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
# 8. FINAL COMPARISON
# ==========================================

print("\n\nFINGER vs BACKGROUND")
print("=" * 65)

print(
    f"{'Index':<12}"
    f"{'Finger':<18}"
    f"{'Background':<18}"
)

for i, index in enumerate(sample_indices):

    print(
        f"{index:<12}"
        f"{finger_changes[i]:<18.4f}"
        f"{background_changes[i]:<18.4f}"
    )


# ==========================================
# 9. AVERAGE RESULTS
# ==========================================

average_finger_change = (
    sum(finger_changes) / len(finger_changes)
)

average_background_change = (
    sum(background_changes) / len(background_changes)
)

print("\nAVERAGE TIGER PROBABILITY CHANGES")
print("=" * 60)

print(
    f"Finger occlusion:     "
    f"{average_finger_change:+.4f}"
)

print(
    f"Background occlusion: "
    f"{average_background_change:+.4f}"
)

print("\nAnalysis completed.")
