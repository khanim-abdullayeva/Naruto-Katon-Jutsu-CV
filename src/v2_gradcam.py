import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from model import KatonCNNv2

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
    torch.load("katon_cnn_v2.pth", weights_only = True)
)

model.eval()

# Target layer: last convolutional layer
target_layer = model.features[8]

print("Target layer:", target_layer)

# Store activations and gradients
activations = {}
gradients = {}

def forward_hook(module, input, output):
    activations["value"] = output

def backward_hook(module, grad_input, grad_output):
    gradients["value"] = grad_output[0]


# Register hooks
forward_handle = target_layer.register_forward_hook(forward_hook)

backward_handle = target_layer.register_full_backward_hook(
    backward_hook
)

def generate_gradcam(image, class_idx):

    model.zero_grad()

    image = image.unsqueeze(0)

    output = model(image)

    score = output[0, class_idx]
    score.backward()

    # Get activations and gradients
    activation = activations["value"]
    gradient = gradients["value"]

    # Calculate channel weights
    weights = gradient.mean(dim = (2, 3), keepdim = True)

    # Generate CAM
    cam = (weights * activation).sum(dim = 1, keepdim = True)
    cam = F.relu(cam)

    # Resize CAM to original image size
    cam = F.interpolate(
        cam,
        size=(128, 128),
        mode = "bilinear",
        align_corners = False
    )

    # Normalize
    cam = cam.squeeze().detach().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    return cam