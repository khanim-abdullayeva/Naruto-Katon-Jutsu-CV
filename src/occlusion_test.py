
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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

# Find the first correctly classified Tiger image
sample_index = None

with torch.no_grad():
    for i in range(len(images)):
        outputs = model(images[i].unsqueeze(0))
        prediction = outputs.argmax(dim = 1).item()

        if labels[i].item() == 5 and prediction == 5:
            sample_index = i
            break

if sample_index is None:
    raise ValueError("No correctly classified Tiger images found.")

# Select the image
input_image = images[sample_index].unsqueeze(0)

# Get original prediction probabilities
with torch.no_grad():
    outputs = model(input_image)
    probabilities = torch.softmax(outputs, dim = 1)[0]

print("Image index:", sample_index)
print("Actual class: tiger")
print("Predicted class:", class_names[outputs.argmax(dim = 1).item()])
print("\nOriginal class probabilities:")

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
        masked_probabilities = torch.softmax(masked_outputs, dim = 1)[0]

    predicted_class = masked_outputs.argmax(dim = 1).item()

    print(f"\n{name}")
    print(f"Predicted: {class_names[predicted_class]}")
    print("Class probabilities:")

    for class_name, probability in zip(class_names, masked_probabilities):
        print(f"{class_name}: {probability.item():.4f}")


# Combined four-finger region
combined_fingers = (25, 65, 50, 70)

test_occlusion(
    "Both hands' combined finger region masked",
    [combined_fingers]
)


# Display selected image with coordinates and masking region
original = input_image.squeeze().permute(1, 2, 0).numpy()

fig, ax = plt.subplots(figsize = (9, 9))
ax.imshow(original)

rectangle = patches.Rectangle(
    (50, 25),
    20,
    40,
    linewidth = 2,
    edgecolor = "red",
    facecolor = "none"
)

ax.add_patch(rectangle)

ax.set_xticks(range(0, 129, 10))
ax.set_yticks(range(0, 129, 10))

ax.grid()
ax.set_xlabel("X coordinates")
ax.set_ylabel("Y coordinates")
ax.set_title("Tiger image - combined finger region")

plt.show()
