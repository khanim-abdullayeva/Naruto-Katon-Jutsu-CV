
import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# Load training dataset
train_data = torch.load(
    "data/train_dataset.pt",
    weights_only=True
)

# Define augmentation
train_augmentation = transforms.Compose([
    transforms.RandomRotation(
        degrees = 8,
        fill = 230
    ),
    transforms.ColorJitter(
        brightness = 0.15,
        contrast = 0.15
    ),
    transforms.RandomAffine(
        degrees = 0,
        translate = (0.04, 0.04),
        fill = 230
    )
])

# Select one image
image = train_data["images"][0]
label = train_data["labels"][0].item()

# Convert tensor to PIL Image
image = image.permute(1, 2, 0)
image = (image * 255).clamp(0, 255).byte().numpy()
image = Image.fromarray(image)

# Display original and augmented images
fig, axes = plt.subplots(1, 4, figsize=(14, 4))

axes[0].imshow(image)
axes[0].set_title("Original")

for i in range(1, 4):
    augmented_image = train_augmentation(image)
    axes[i].imshow(augmented_image)
    axes[i].set_title(f"Augmented {i}")

for ax in axes:
    ax.axis("off")

plt.suptitle(f"Class: {label}")
plt.tight_layout()
plt.show()
