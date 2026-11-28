import cv2

def preprocess_image(image):
    resized_frame = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    normalized_frame = (resized_frame / 255.0).astype("float32")
    normalized_frame_rgb = cv2.cvtColor(normalized_frame, cv2.COLOR_BGR2RGB)

    return normalized_frame_rgb