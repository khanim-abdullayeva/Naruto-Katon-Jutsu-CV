
import torch
from model import KatonCNN

class_names = [
    "snake", "ram", "monkey",
    "boar", "horse", "tiger", "other"
]

validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

model = KatonCNN()

model.load_state_dict(
    torch.load(
        "katon_augmented_model.pth",
        map_location = "cpu",
        weights_only = True
    )
)

model.eval()

sample_indices = [1456, 1529, 1622, 1685, 1751]

finger_regions = {
    1456: (66, 81, 48, 79),
    1529: (61, 79, 54, 94),
    1622: (54, 70, 38, 73),
    1685: (75, 92, 29, 57),
    1751: (55, 70, 26, 64)
}

background_regions = {
    1456: (0, 12, 48, 79),
    1529: (0, 12, 54, 94),
    1622: (0, 12, 38, 73),
    1685: (0, 12, 29, 57),
    1751: (0, 12, 26, 64)
}

palm_regions = {
    1456: (63, 81, 78, 99),
    1529: (59, 77, 94, 118),
    1622: (50, 70, 76, 94),
    1685: (75, 92, 56, 75),
    1751: (55, 70, 63, 77)
}

regions = {
    "Original": None,
    "Finger": finger_regions,
    "Background": background_regions,
    "Palm": palm_regions
}

print("=" * 75)
print("SNAKE AND TIGER PROBABILITY ANALYSIS")
print("=" * 75)

for index in sample_indices:

    if labels[index].item() != 5:
        print(f"Skipping image {index}: actual class is not Tiger.")
        continue

    input_image = images[index].unsqueeze(0)

    print(f"\n{'=' * 75}")
    print(f"IMAGE INDEX: {index}")
    print(f"Actual class: {class_names[labels[index].item()]}")
    print("-" * 75)

    for region_name, region_dict in regions.items():

        test_image = input_image.clone()

        if region_dict is not None:
            x1, x2, y1, y2 = region_dict[index]
            test_image[:, :, y1:y2, x1:x2] = 0.5

        with torch.no_grad():
            outputs = model(test_image)
            probabilities = torch.softmax(outputs, dim = 1)[0]

        prediction = outputs.argmax(dim = 1).item()

        snake_probability = probabilities[0].item()
        tiger_probability = probabilities[5].item()

        difference = snake_probability - tiger_probability

        print(f"\n{region_name}:")
        print(f"Prediction: {class_names[prediction]}")
        print(f"Snake probability: {snake_probability:.4f}")
        print(f"Tiger probability: {tiger_probability:.4f}")
        print(f"Snake - Tiger difference: {difference:+.4f}")

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)
