
import torch

from model import KatonCNNv2

class_names = [
    "snake", "ram", "monkey", "boar",
    "horse", "tiger", "other"
]

# Load validation dataset
validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

# Load model
model = KatonCNNv2()

model.load_state_dict(
    torch.load(
        "katon_cnn_v2.pth",
        map_location = "cpu",
        weights_only = True
    )
)

model.eval()

sample_indices = [1456, 1529, 1622, 1685, 1751]

background_regions = {
    1456: (5, 36, 5, 120),
    1529: (5, 23, 5, 120),
    1622: (5, 27, 5, 120),
    1685: (5, 45, 5, 120),
    1751: (5, 45, 5, 120)
}

probability_changes = []

print("=" * 60)
print("KatonCNNv2 - BACKGROUND OCCLUSION ANALYSIS")
print("=" * 60)

for index in sample_indices:

    image = images[index].clone()

    actual_class = labels[index].item()

    if actual_class != 5:
        print(f"Skipping image {index}: not a Tiger sample.")
        continue

    # Before occlusion
    with torch.no_grad():
        original_output = model(image.unsqueeze(0))
        original_probs = torch.softmax(original_output, dim=1)

    original_tiger_prob = original_probs[0, 5].item()
    original_prediction = original_output.argmax(dim = 1).item()

    # Apply background occlusion
    masked_image = image.clone()

    x1, x2, y1, y2 = background_regions[index]

    masked_image[:, y1:y2, x1:x2] = 0.5

    # After occlusion
    with torch.no_grad():
        masked_output = model(masked_image.unsqueeze(0))
        masked_probs = torch.softmax(masked_output, dim = 1)

    masked_tiger_prob = masked_probs[0, 5].item()
    masked_prediction = masked_output.argmax(dim = 1).item()

    change = masked_tiger_prob - original_tiger_prob
    probability_changes.append(change)

    print(f"\nImage index: {index}")
    print(f"Actual class: {class_names[actual_class]}")

    print("\nBefore occlusion:")
    print(f"Prediction: {class_names[original_prediction]}")
    print(f"Tiger probability: {original_tiger_prob:.4f}")

    print("\nAfter background occlusion:")
    print(f"Prediction: {class_names[masked_prediction]}")
    print(f"Tiger probability: {masked_tiger_prob:.4f}")

    print(f"\nTiger probability change: {change:+.4f}")
    print("-" * 60)

# Final results
average_change = sum(probability_changes) / len(probability_changes)

print("\nFINAL RESULTS")
print("=" * 60)
print(f"Samples analyzed: {len(probability_changes)}")
print(f"Average Tiger probability change: {average_change:+.4f}")
