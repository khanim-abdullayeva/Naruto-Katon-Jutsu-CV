
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from model import KatonCNNv2


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

DATA_PATH = Path("data/validation_dataset.pt")
MODEL_PATH = Path("katon_cnn_v2.pth")
TASK_PATH = Path("models/hand_landmarker.task")

OUTPUT_DIR = Path("results") / "hand_region_analysis"
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

OUTPUT_PATH = (
    OUTPUT_DIR / "v2_hand_region_crops.png"
)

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
PADDING_RATIO = 0.25


# --------------------------------------------------
# 2. CHECK MODEL FILE
# --------------------------------------------------

if not TASK_PATH.exists():
    raise FileNotFoundError(
        f"MediaPipe model not found: {TASK_PATH}"
    )


# --------------------------------------------------
# 3. LOAD VALIDATION DATA
# --------------------------------------------------

print("Loading validation dataset...")

validation_data = torch.load(
    DATA_PATH,
    map_location = DEVICE,
    weights_only = True
)

images = validation_data["images"]
labels = validation_data["labels"]

print(f"Validation samples: {len(images)}")
print(f"Image shape: {images.shape}")


# --------------------------------------------------
# 4. LOAD V2 MODEL
# --------------------------------------------------

print("\nLoading KatonCNNv2...")

model = KatonCNNv2().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location = DEVICE,
        weights_only = True
    )
)

model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 5. GET MODEL PREDICTIONS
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
# 6. SELECT CONFUSION SAMPLES
# --------------------------------------------------

confusion_samples = {}

print("\nSelected confusion pairs:")

for true_class, predicted_class in CONFUSION_PAIRS:

    indices = np.where(
        (true_labels == true_class) &
        (all_predictions == predicted_class)
    )[0]

    positions = np.linspace(
        0,
        len(indices) - 1,
        min(SAMPLES_PER_PAIR, len(indices)),
        dtype = int
    ) if len(indices) > 0 else []

    selected_indices = indices[positions]

    confusion_samples[
        (true_class, predicted_class)
    ] = selected_indices

    print(
        f"{CLASS_NAMES[true_class]} -> "
        f"{CLASS_NAMES[predicted_class]}: "
        f"{len(indices)} errors, "
        f"{len(selected_indices)} selected"
    )


# --------------------------------------------------
# 7. INITIALIZE MEDIAPIPE HAND LANDMARKER
# --------------------------------------------------

print("\nInitializing MediaPipe Hand Landmarker...")

base_options = python.BaseOptions(
    model_asset_path = str(TASK_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options = base_options,
    running_mode = vision.RunningMode.IMAGE,
    num_hands = 2,
    min_hand_detection_confidence = 0.5,
    min_hand_presence_confidence = 0.5
)

landmarker = vision.HandLandmarker.create_from_options(
    options
)


# --------------------------------------------------
# 8. DETECT HANDS AND CROP HAND REGION
# --------------------------------------------------

def detect_and_crop_hand(image_tensor):

    image = image_tensor.detach().cpu().numpy()

    # Convert CHW to HWC
    image = np.transpose(image, (1, 2, 0))

    # Convert to uint8 RGB for MediaPipe
    image_uint8 = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data = image_uint8
    )

    detection_result = landmarker.detect(mp_image)

    if not detection_result.hand_landmarks:
        return None

    height, width = image_uint8.shape[:2]

    x_coordinates = []
    y_coordinates = []

    for hand_landmarks in detection_result.hand_landmarks:

        for landmark in hand_landmarks:

            x_coordinates.append(
                landmark.x * width
            )

            y_coordinates.append(
                landmark.y * height
            )

    # Bounding box around all detected hands
    x_min = min(x_coordinates)
    x_max = max(x_coordinates)

    y_min = min(y_coordinates)
    y_max = max(y_coordinates)

    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    box_width = x_max - x_min
    box_height = y_max - y_min

    # Add padding and make the crop square
    side = max(box_width, box_height)
    side = side * (1 + 2 * PADDING_RATIO)

    side = min(side, width, height)

    half_side = side / 2

    x1 = int(round(center_x - half_side))
    y1 = int(round(center_y - half_side))

    # Keep square crop inside image boundaries
    x1 = max(0, min(x1, width - int(side)))
    y1 = max(0, min(y1, height - int(side)))

    x2 = x1 + int(side)
    y2 = y1 + int(side)

    cropped = image_uint8[y1:y2, x1:x2]

    if cropped.size == 0:
        return None

    cropped = cv2.resize(
        cropped,
        (128, 128),
        interpolation = cv2.INTER_AREA
    )

    return cropped


# --------------------------------------------------
# 9. PROCESS SELECTED SAMPLES
# --------------------------------------------------

results = []

detection_success = 0
detection_failed = 0

print("\nDetecting and cropping hands...")

for (true_class, predicted_class), indices in (
    confusion_samples.items()
):

    for idx in indices:

        cropped = detect_and_crop_hand(images[idx])

        if cropped is None:

            detection_failed += 1

            results.append({
                "index": int(idx),
                "true_class": true_class,
                "predicted_class": predicted_class,
                "crop": None
            })

            print(f"Index {idx}: No hand detected")

        else:

            detection_success += 1

            results.append({
                "index": int(idx),
                "true_class": true_class,
                "predicted_class": predicted_class,
                "crop": cropped
            })

            print(f"Index {idx}: Hand detected")

landmarker.close()


# --------------------------------------------------
# 10. PRINT DETECTION SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("HAND DETECTION SUMMARY")
print("=" * 65)

print(f"Total samples: {len(results)}")
print(f"Successful detections: {detection_success}")
print(f"Failed detections: {detection_failed}")

if results:
    print(
        f"Detection rate: "
        f"{detection_success / len(results) * 100:.2f}%"
    )


# --------------------------------------------------
# 11. VISUALIZE CROPPED HAND REGIONS
# --------------------------------------------------

fig, axes = plt.subplots(
    nrows = len(CONFUSION_PAIRS),
    ncols = SAMPLES_PER_PAIR,
    figsize = (20, 11)
)

for row, (true_class, predicted_class) in enumerate(
    CONFUSION_PAIRS
):

    pair_results = [
        result for result in results
        if result["true_class"] == true_class
        and result["predicted_class"] == predicted_class
    ]

    for col in range(SAMPLES_PER_PAIR):

        ax = axes[row, col]

        if col >= len(pair_results):
            ax.axis("off")
            continue

        result = pair_results[col]

        if result["crop"] is None:

            ax.text(
                0.5,
                0.5,
                "No hand detected",
                ha = "center",
                va = "center",
                fontsize = 8
            )

        else:

            ax.imshow(result["crop"])

        ax.set_title(
            f"Index: {result['index']}",
            fontsize = 8
        )

        ax.axis("off")

    axes[row, 0].set_ylabel(
        f"{CLASS_NAMES[true_class]}\n"
        f"→ {CLASS_NAMES[predicted_class]}",
        fontsize = 10,
        fontweight = "bold",
        rotation = 0,
        labelpad = 65,
        va = "center"
    )

fig.suptitle(
    "V2 - Hand Region Cropping Analysis",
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

plt.savefig(
    OUTPUT_PATH,
    dpi = 300,
    bbox_inches = "tight"
)

print("\n" + "=" * 65)
print(f"Visualization saved to: {OUTPUT_PATH}")
print("=" * 65)

plt.show()
