import cv2
import os
import numpy as np
import torch
from preprocessing import preprocess_image



images =[]
labels = []
class_to_label = {
    "snake" : 0,
    "ram" : 1,
    "monkey" : 2,
    "boar" : 3,
    "horse" : 4,
    "tiger" : 5,
    "other" : 6
}

sessions = ["session_01", "session_02", "session_03"]


for animal in class_to_label:
    for session in sessions:
        session_path = os.path.join("data", animal, session)
        if os.path.exists(session_path):
            image_files = [file for file in os.listdir(session_path) if file.lower().endswith(".jpg")]
        else:
            continue
        for image in image_files:
            image_path = os.path.join(session_path, image)
            image = cv2.imread(image_path)
            if image is not None:
                image_new = preprocess_image(image)
                images.append(image_new)
                labels.append(class_to_label[animal])
            else:
                print(f"Failed to read: {image_path}")

if len(images) == 0:
    raise ValueError("Dataset is empty. No images were loaded.")
images = np.array(images)
labels = np.array(labels)
images_tensor = torch.from_numpy(images)
labels_tensor = torch.from_numpy(labels)
images_tensor = torch.permute(images_tensor, (0,3,1,2))

dataset = {
    "images" : images_tensor,
    "labels" : labels_tensor
}

torch.save(dataset, os.path.join("data", "gesture_dataset.pt"))


