import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

# Load the pretrained model onto the CPU.
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to("cpu")
model.eval()

# Open the image with three colour channels: red, green, blue.
image = Image.open("test.jpg").convert("RGB")

# Apply the image preparation required by these model weights.
preprocess = weights.transforms()
image_tensor = preprocess(image)

# Add a batch dimension: we are sending one image.
batch = image_tensor.unsqueeze(0)

# Run prediction without tracking gradients used during training.
with torch.inference_mode():
    scores = model(batch)

# Find the highest-scoring class and its human-readable label.
class_id = scores[0].argmax().item()
label = weights.meta["categories"][class_id]

print("Predicted label:", label)