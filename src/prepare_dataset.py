
import cv2
import os
import numpy as np
import torch
from preprocessing import preprocess_image


class_to_label = {
    "snake": 0,
    "ram": 1,
    "monkey": 2,
    "boar": 3,
    "horse": 4,
    "tiger": 5,
    "other": 6
}

session_to_file = {
    "session_01": "train_dataset.pt",
    "session_02": "validation_dataset.pt",
    "session_03": "test_dataset.pt"
}

for session, output_file in session_to_file.items():

    images = []
    labels = []

    for animal, label in class_to_label.items():

        session_path = os.path.join("data", animal, session)

        if not os.path.exists(session_path):
            raise FileNotFoundError(f"Missing directory: {session_path}")

        image_files = sorted([
            file for file in os.listdir(session_path)
            if file.lower().endswith(".jpg")
        ])

        if len(image_files) == 0:
            raise ValueError(f"No images found in: {session_path}")

        for image_file in image_files:

            image_path = os.path.join(session_path, image_file)
            image = cv2.imread(image_path)

            if image is not None:
                image_new = preprocess_image(image)
                images.append(image_new)
                labels.append(label)
            else:
                print(f"Failed to read: {image_path}")

    if len(images) == 0:
        raise ValueError(f"Dataset is empty: {session}")

    images_array = np.array(images, dtype = np.float32)
    labels_array = np.array(labels, dtype = np.int64)

    images_tensor = torch.from_numpy(images_array)
    labels_tensor = torch.from_numpy(labels_array)

    images_tensor = torch.permute(images_tensor, (0, 3, 1, 2))

    dataset = {
        "images": images_tensor,
        "labels": labels_tensor
    }

    output_path = os.path.join("data", output_file)
    torch.save(dataset, output_path)

    print(f"{session}: {len(images)} images saved to {output_file}")

