
import torch
import matplotlib.pyplot as plt
from model import KatonCNN

class_names = ["snake", "ram", "monkey", "boar", "horse", "tiger", "other"]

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

# Find the first Other -> Tiger error
error_index = None

with torch.no_grad():
    for i in range(len(images)):
        outputs = model(images[i].unsqueeze(0))
        prediction = outputs.argmax(dim = 1).item()

        if labels[i].item() == 6 and prediction == 5:
            error_index = i
            break

if error_index is None:
    raise ValueError("No Other -> Tiger errors found.")

# Select the image
input_image = images[error_index].unsqueeze(0)

# Get original prediction probabilities
with torch.no_grad():
    outputs = model(input_image)
    probabilities = torch.softmax(outputs, dim = 1)[0]

print("Image index:", error_index)
print("Actual class: other")
print("Predicted class:", class_names[outputs.argmax(dim = 1).item()])
print("\nClass probabilities:")

for name, probability in zip(class_names, probabilities):
    print(f"{name}: {probability.item():.4f}")


# Occlusion test
def test_occlusion(name, regions):
    masked_image = input_image.clone()

    # Replace selected regions with neutral gray
    for y1, y2, x1, x2 in regions:
        masked_image[:, :, y1:y2, x1:x2] = 0.5

    with torch.no_grad():
        masked_outputs = model(masked_image)
        masked_probabilities = torch.softmax(masked_outputs, dim=1)[0]

    tiger_probability = masked_probabilities[5].item()

    predicted_class = masked_outputs.argmax(dim=1).item()

    print(f"\n{name}")
    print(f"Predicted: {class_names[predicted_class]}")
    print(f"Tiger probability: {tiger_probability:.4f}")


left_fingers = (63, 88, 35, 57)
right_fingers = (62, 85, 90, 110)

test_occlusion("Image-left four fingers masked", [left_fingers])
test_occlusion("Image-right four fingers masked", [right_fingers])

test_occlusion(
    "Both four fingers masked",
    [left_fingers, right_fingers]
)

# Display selected image with coordinates
original = input_image.squeeze().permute(1, 2, 0).numpy()

plt.figure(figsize = (9, 9))
plt.imshow(original)

plt.xticks(range(0, 129, 10))
plt.yticks(range(0, 129, 10))

plt.grid()
plt.xlabel("X coordinates")
plt.ylabel("Y coordinates")
plt.title("Selected image - coordinate reference")

plt.gca().add_patch(
    plt.Rectangle(
        (35, 63), 22, 25,
        linewidth = 2,
        edgecolor = "red",
        facecolor = "none"
    )
)

plt.gca().add_patch(
    plt.Rectangle(
        (90, 62), 20, 23,
        linewidth = 2,
        edgecolor = "blue",
        facecolor = "none"
    )
)

plt.show()
