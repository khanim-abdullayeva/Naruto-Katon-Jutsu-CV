
import torch
import torch.nn as nn
import numpy as np

from model import KatonCNNv2


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = "katon_cnn_v2.pth"
DATASET_PATH = "data/validation_dataset.pt"

CLASS_NAMES = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

TIGER_CLASS = 5

sample_indices = [1554, 1638, 1579, 1600, 1550]

face_rectangles = {
    1554: (50, 74, 29, 80),
    1638: (54, 80, 19, 66),
    1579: (80, 104, 26, 77),
    1600: (83, 120, 35, 102),
    1550: (49, 75, 28, 79)
}


# --------------------------------------------------
# 2. Load model
# --------------------------------------------------

model = KatonCNNv2().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location = DEVICE,
    weights_only = True
)

model.load_state_dict(checkpoint)
model.eval()


# --------------------------------------------------
# 3. Load validation dataset
# --------------------------------------------------

validation_data = torch.load(
    DATASET_PATH,
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]


# --------------------------------------------------
# 4. Occlusion function
# --------------------------------------------------

def apply_face_occlusion(image, rectangle):
    occluded_image = image.clone()

    x1, x2, y1, y2 = rectangle

    occluded_image[:, y1:y2, x1:x2] = 0.5

    return occluded_image


# --------------------------------------------------
# 5. Run analysis
# --------------------------------------------------

print("=" * 65)
print("KatonCNNv2 - CORRECT TIGER FACE OCCLUSION ANALYSIS")
print("=" * 65)

tiger_probability_changes = []

for index in sample_indices:

    image = images[index].clone()
    actual_class = labels[index].item()

    x1, x2, y1, y2 = face_rectangles[index]

    original_input = image.unsqueeze(0).to(DEVICE)

    occluded_image = apply_face_occlusion(
        image,
        face_rectangles[index]
    )

    occluded_input = occluded_image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        original_output = model(original_input)
        occluded_output = model(occluded_input)

        original_probs = torch.softmax(original_output, dim = 1)
        occluded_probs = torch.softmax(occluded_output, dim = 1)

    original_prediction = original_output.argmax(dim = 1).item()
    occluded_prediction = occluded_output.argmax(dim = 1).item()

    original_tiger_prob = original_probs[0, TIGER_CLASS].item()
    occluded_tiger_prob = occluded_probs[0, TIGER_CLASS].item()

    probability_change = (
        occluded_tiger_prob - original_tiger_prob
    )

    tiger_probability_changes.append(probability_change)

    print(f"\nImage index: {index}")
    print(f"Actual class: {CLASS_NAMES[actual_class]}")

    print("\nBefore occlusion:")
    print(f"Prediction: {CLASS_NAMES[original_prediction]}")
    print(f"Tiger probability: {original_tiger_prob:.4f}")

    print("\nAfter face occlusion:")
    print(f"Prediction: {CLASS_NAMES[occluded_prediction]}")
    print(f"Tiger probability: {occluded_tiger_prob:.4f}")

    print(f"\nTiger probability change: {probability_change:+.4f}")

    print("-" * 65)


# --------------------------------------------------
# 6. Average result
# --------------------------------------------------

average_change = np.mean(tiger_probability_changes)

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

print(f"Number of samples: {len(sample_indices)}")
print(f"Average Tiger probability change: {average_change:+.4f}")

print("=" * 65)
