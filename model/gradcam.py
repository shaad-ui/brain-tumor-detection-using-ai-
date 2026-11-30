"""Optional Grad-CAM overlay for the selected class."""
import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from .core import IMAGE_SIZE, square_pad


@torch.enable_grad()
def gradcam(model, tensor, image):
    # The last convolutional feature map feeds the MobileNetV2 classifier.
    features = model.features(tensor.requires_grad_(True))
    logits = model.classifier(features.mean(dim=(2, 3)))
    probabilities = logits.softmax(dim=1).detach()
    target = int(logits.argmax(dim=1).item())
    gradient, = torch.autograd.grad(logits[0, target], features)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (weights * features).sum(dim=1)[0].relu().detach().cpu()
    peak = float(heat.max())
    if not np.isfinite(peak) or peak <= 1e-12:
        return probabilities, None

    heat_image = Image.fromarray((heat.numpy() * (255.0 / peak)).astype(np.uint8))
    heat_image = heat_image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    color = Image.new("RGBA", heat_image.size, (255, 91, 29))
    color.putalpha(heat_image.point(lambda value: int(0.65 * value)))
    background = square_pad(image).resize(heat_image.size, Image.Resampling.BILINEAR)
    overlay = Image.alpha_composite(background.convert("RGBA"), color).convert("RGB")
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return probabilities, uri
