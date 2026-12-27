
import torch
import matplotlib.pyplot as plt
import pandas as pd

from model import KatonCNNv2

# --------------------------------------------------
# 1. Load dataset and model
# --------------------------------------------------

validation_data = torch.load(
    "data/validation_dataset.pt",
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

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

# --------------------------------------------------
# 2. Occlusion regions
# --------------------------------------------------

palm_regions = {
    1456: (63, 81, 78, 99),
    1529: (59, 77, 94, 118),
    1622: (50, 70, 76, 94),
    1685: (75, 92, 56, 75),
    1751: (55, 70, 63, 77)
}

face_polygons = {
    1456: [
        [(69, 29), (78, 29), (83, 34), (77, 39), (68, 39)],
        [(65, 40), (70, 40), (72, 50), (70, 58), (66, 55)],
        [(75, 39), (85, 38), (86, 50), (83, 66), (79, 55)]
    ],
    1529: [
        [(57, 26), (68, 26), (75, 31), (70, 37), (57, 36)],
        [(53, 36), (69, 37), (67, 49), (61, 71), (56, 71)],
        [(71, 37), (77, 35), (79, 45), (77, 66), (68, 54)]
    ]
}

face_rectangles = {
    1622: (73, 97, 39, 75),
    1685: (94, 113, 45, 82),
    1751: (78, 102, 48, 91)
}

background_regions = {
    1456: (5, 36, 5, 120),
    1529: (5, 23, 5, 120),
    1622: (5, 27, 5, 120),
    1685: (5, 45, 5, 120),
    1751: (5, 45, 5, 120)
}

# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------

def point_inside_polygon(x, y, polygon):
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if (yi > y) != (yj > y):
            intersection = (
                (xj - xi) * (y - yi) / (yj - yi) + xi
            )

            if x < intersection:
                inside = not inside

        j = i

    return inside


def apply_face_occlusion(image, index):
    masked_image = image.clone()

    if index in face_polygons:
        for polygon in face_polygons[index]:
            xs = [point[0] for point in polygon]
            ys = [point[1] for point in polygon]

            for y in range(min(ys), max(ys) + 1):
                for x in range(min(xs), max(xs) + 1):
                    if point_inside_polygon(x, y, polygon):
                        masked_image[:, y, x] = 0.5

    else:
        x1, x2, y1, y2 = face_rectangles[index]
        masked_image[:, y1:y2, x1:x2] = 0.5

    return masked_image


def apply_occlusion(image, region, index):
    masked_image = image.clone()

    if region == "palm":
        x1, x2, y1, y2 = palm_regions[index]
        masked_image[:, y1:y2, x1:x2] = 0.5

    elif region == "face":
        masked_image = apply_face_occlusion(image, index)

    elif region == "background":
        x1, x2, y1, y2 = background_regions[index]
        masked_image[:, y1:y2, x1:x2] = 0.5

    return masked_image


def get_tiger_probability(image):
    with torch.no_grad():
        output = model(image.unsqueeze(0))
        probabilities = torch.softmax(output, dim = 1)

    return probabilities[0, 5].item()


# --------------------------------------------------
# 4. Run comparison
# --------------------------------------------------

results = []

for index in sample_indices:

    if labels[index].item() != 5:
        continue

    image = images[index].clone()

    original_probability = get_tiger_probability(image)

    result = {
        "Image": index,
        "Original": original_probability
    }

    for region in ["palm", "face", "background"]:

        masked_image = apply_occlusion(
            image,
            region,
            index
        )

        probability = get_tiger_probability(masked_image)

        result[region.capitalize()] = probability
        result[f"{region.capitalize()} Change"] = (
            probability - original_probability
        )

    results.append(result)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

df = pd.DataFrame(results)

print("\nOCCLUSION COMPARISON")
print("=" * 80)

print(df.round(4).to_string(index = False))

print("\nAVERAGE PROBABILITY CHANGES")
print("=" * 80)

average_changes = {
    "Palm": df["Palm Change"].mean(),
    "Face": df["Face Change"].mean(),
    "Background": df["Background Change"].mean()
}

for region, change in average_changes.items():
    print(f"{region}: {change:+.4f}")


# --------------------------------------------------
# 6. Visualization
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    average_changes.keys(),
    average_changes.values()
)

plt.axhline(0, linewidth = 1)
plt.ylabel("Average Tiger Probability Change")
plt.title("KatonCNNv2 - Occlusion Comparison")

plt.tight_layout()
plt.show()
