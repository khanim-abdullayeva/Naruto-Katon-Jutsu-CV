
import torch
from model import KatonCNNv2


# Class labels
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


# Load V2 model
model = KatonCNNv2()

model.load_state_dict(
    torch.load(
        "katon_cnn_v2.pth",
        map_location = "cpu",
        weights_only = True
    )
)

model.eval()


# Selected Tiger samples
sample_indices = [1456, 1529, 1622, 1685, 1751]


# Confirmed palm coordinates
palm_regions = {
    1456: (63, 81, 78, 99),
    1529: (59, 77, 94, 118),
    1622: (50, 70, 76, 94),
    1685: (75, 92, 56, 75),
    1751: (55, 70, 63, 77)
}


tiger_changes = []

print("=" * 60)
print("KatonCNNv2 - PALM OCCLUSION ANALYSIS")
print("=" * 60)


for index in sample_indices:

    actual_class = labels[index].item()

    if actual_class != 5:
        print(f"Warning: Image {index} is not Tiger!")
        continue

    # Original image
    input_image = images[index].unsqueeze(0)

    with torch.no_grad():

        original_outputs = model(input_image)

        original_probabilities = torch.softmax(
            original_outputs, dim = 1
        )[0]

    original_prediction = original_outputs.argmax(dim = 1).item()

    original_tiger_probability = original_probabilities[5].item()


    # Apply palm occlusion
    masked_image = input_image.clone()

    x1, x2, y1, y2 = palm_regions[index]

    masked_image[:, :, y1:y2, x1:x2] = 0.5


    with torch.no_grad():

        masked_outputs = model(masked_image)

        masked_probabilities = torch.softmax(
            masked_outputs, dim = 1
        )[0]

    masked_prediction = masked_outputs.argmax(dim = 1).item()

    masked_tiger_probability = masked_probabilities[5].item()


    # Calculate probability change
    change = (
        masked_tiger_probability -
        original_tiger_probability
    )

    tiger_changes.append(change)


    print(f"\nImage index: {index}")
    print(f"Actual class: {class_names[actual_class]}")

    print("\nBefore occlusion:")
    print(f"Prediction: {class_names[original_prediction]}")
    print(f"Tiger probability: {original_tiger_probability:.4f}")

    print("\nAfter palm occlusion:")
    print(f"Prediction: {class_names[masked_prediction]}")
    print(f"Tiger probability: {masked_tiger_probability:.4f}")

    print(f"\nTiger probability change: {change:+.4f}")

    print("-" * 60)


# Average change
if tiger_changes:

    average_change = sum(tiger_changes) / len(tiger_changes)

    print("\nFINAL RESULTS")
    print("=" * 60)

    print(f"Samples analyzed: {len(tiger_changes)}")

    print(
        f"Average Tiger probability change: "
        f"{average_change:+.4f}"
    )
