
import torch
import torch.nn.functional as F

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


# Face polygons for images 1456 and 1529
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


# Face rectangles for remaining images
face_rectangles = {
    1622: (73, 97, 39, 75),
    1685: (94, 113, 45, 82),
    1751: (78, 102, 48, 91)
}


# Apply polygon mask using ray casting
def point_inside_polygon(x, y, polygon):

    inside = False

    j = len(polygon) - 1

    for i in range(len(polygon)):

        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if ((yi > y) != (yj > y)):

            intersection = (
                (xj - xi) * (y - yi) / (yj - yi) + xi
            )

            if x < intersection:
                inside = not inside

        j = i

    return inside


def apply_face_occlusion(image, index):

    masked_image = image.clone()

    # Polygon masking
    if index in face_polygons:

        for polygon in face_polygons[index]:

            xs = [point[0] for point in polygon]
            ys = [point[1] for point in polygon]

            x_min = max(0, min(xs))
            x_max = min(127, max(xs))

            y_min = max(0, min(ys))
            y_max = min(127, max(ys))

            for y in range(y_min, y_max + 1):

                for x in range(x_min, x_max + 1):

                    if point_inside_polygon(x, y, polygon):
                        masked_image[:, y, x] = 0.5

    # Rectangle masking
    else:

        x1, x2, y1, y2 = face_rectangles[index]

        masked_image[:, y1:y2, x1:x2] = 0.5

    return masked_image


# Face occlusion analysis
tiger_changes = []

print("=" * 60)
print("KatonCNNv2 - FACE OCCLUSION ANALYSIS")
print("=" * 60)


for index in sample_indices:

    actual_class = labels[index].item()

    if actual_class != 5:
        print(f"Warning: Image {index} is not Tiger!")
        continue

    input_image = images[index].clone()

    # Original prediction
    with torch.no_grad():

        original_outputs = model(input_image.unsqueeze(0))

        original_probabilities = torch.softmax(
            original_outputs, dim = 1
        )[0]

    original_prediction = original_outputs.argmax(dim = 1).item()

    original_tiger_probability = original_probabilities[5].item()


    # Apply face occlusion
    masked_image = apply_face_occlusion(
        input_image,
        index
    )

    # Prediction after occlusion
    with torch.no_grad():

        masked_outputs = model(masked_image.unsqueeze(0))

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

    print("\nAfter face occlusion:")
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
