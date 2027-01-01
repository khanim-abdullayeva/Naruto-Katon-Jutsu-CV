
import torch
import numpy as np
import matplotlib.pyplot as plt

from model import KatonCNNv2


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Snake", "Ram", "Monkey",
    "Boar", "Horse", "Tiger", "Other"
]

CONFUSION_PAIRS = [
    (5, 1),  # Tiger -> Ram
    (3, 5),  # Boar -> Tiger
    (0, 1),  # Snake -> Ram
    (6, 1)   # Other -> Ram
]

SAMPLES_PER_PAIR = 10


# --------------------------------------------------
# 2. LOAD VALIDATION DATA
# --------------------------------------------------

print("Loading validation dataset...")

validation_data = torch.load(
    "data/validation_dataset.pt",
    map_location = DEVICE,
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

print(f"Validation samples: {len(images)}")


# --------------------------------------------------
# 3. LOAD V2 MODEL
# --------------------------------------------------

print("\nLoading KatonCNNv2...")

model = KatonCNNv2().to(DEVICE)

model.load_state_dict(
    torch.load(
        "katon_cnn_v2.pth",
        map_location = DEVICE,
        weights_only = True
    )
)

model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 4. GET ALL PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

all_predictions = []

with torch.no_grad():

    for start in range(0, len(images), 32):

        batch = images[start:start + 32].to(DEVICE)

        outputs = model(batch)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

all_predictions = np.array(all_predictions)
true_labels = labels.cpu().numpy()


# --------------------------------------------------
# 5. VERIFY CONFUSION COUNTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLASS CONFUSION ANALYSIS")
print("=" * 70)

confusion_samples = {}

for true_class, predicted_class in CONFUSION_PAIRS:

    indices = np.where(
        (true_labels == true_class) &
        (all_predictions == predicted_class)
    )[0]

    confusion_samples[(true_class, predicted_class)] = indices

    print(
        f"{CLASS_NAMES[true_class]} -> "
        f"{CLASS_NAMES[predicted_class]}: "
        f"{len(indices)} errors"
    )


# --------------------------------------------------
# 6. SELECT REPRESENTATIVE SAMPLES
# --------------------------------------------------

def select_samples(indices, count):

    if len(indices) == 0:
        return []

    positions = np.linspace(
        0,
        len(indices) - 1,
        min(count, len(indices)),
        dtype = int
    )

    return indices[positions]


# --------------------------------------------------
# 7. VISUALIZE CONFUSION PAIRS
# --------------------------------------------------

fig, axes = plt.subplots(
    nrows = len(CONFUSION_PAIRS),
    ncols = SAMPLES_PER_PAIR,
    figsize = (20, 11)
)

for row, (true_class, predicted_class) in enumerate(
    CONFUSION_PAIRS
):

    indices = confusion_samples[
        (true_class, predicted_class)
    ]

    selected_indices = select_samples(
        indices,
        SAMPLES_PER_PAIR
    )

    for col in range(SAMPLES_PER_PAIR):

        ax = axes[row, col]

        if col >= len(selected_indices):
            ax.axis("off")
            continue

        idx = selected_indices[col]

        image = images[idx].cpu().numpy()
        image = np.transpose(image, (1, 2, 0))
        image = np.clip(image, 0, 1)

        ax.imshow(image)

        ax.set_title(
            f"Index: {idx}",
            fontsize = 8
        )

        ax.axis("off")

    axes[row, 0].set_ylabel(
        f"{CLASS_NAMES[true_class]}\n"
        f"→ {CLASS_NAMES[predicted_class]}",
        fontsize = 11,
        fontweight = "bold",
        rotation = 0,
        labelpad = 65,
        va = "center"
    )

fig.suptitle(
    "V2 - Major Class Confusion Analysis",
    fontsize = 16,
    fontweight = "bold"
)

fig.subplots_adjust(
    left = 0.12,
    right = 0.99,
    top = 0.92,
    bottom = 0.04,
    hspace = 0.35,
    wspace = 0.12
)

plt.show()
