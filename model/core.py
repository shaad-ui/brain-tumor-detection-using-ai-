"""The input and model contract shared by training and serving."""
import warnings

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

CLASSES = ("glioma", "meningioma", "pituitary", "notumor")
LABELS = ("Glioma", "Meningioma", "Pituitary", "No Tumor")
IMAGE_SIZE = 224
IMAGE_FORMATS = {"JPEG", "PNG"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_PIXELS = 16_000_000
SCHEMA_VERSION = 1

NOTES = (
    "Glioma received the highest model score for this image. A qualified radiologist should interpret the complete MRI study.",
    "Meningioma received the highest model score for this image. A qualified radiologist should interpret the complete MRI study.",
    "Pituitary received the highest model score for this image. A qualified radiologist should interpret the complete MRI study.",
    "No Tumor received the highest model score for this image. This result cannot rule out a tumor or other abnormality. A qualified radiologist should interpret the complete MRI study.",
)


def read_image(stream):
    """Decode one bounded JPEG/PNG frame before exposing pixels to the model."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as source:
                if source.format not in IMAGE_FORMATS:
                    raise ValueError("Upload a JPEG or PNG image.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Upload a single-frame image.")
                if min(source.size) < 32 or max(source.size) > 4096 or source.width * source.height > MAX_PIXELS:
                    raise ValueError("Use an image with sides of 32–4,096 pixels and at most 16 megapixels.")
                return ImageOps.exif_transpose(source).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Image exceeds the allowed pixel count.") from exc
    except (OSError, SyntaxError, EOFError) as exc:
        raise ValueError("The file is not a readable JPEG or PNG image.") from exc


def image_transform(augment=False):
    # Keep the complete field of view and pad to square before resizing.
    steps = [
        transforms.Lambda(square_pad),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    ]
    if augment:
        steps += [
            transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.95, 1.05),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
    return transforms.Compose(steps)


def square_pad(image):
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    return ImageOps.expand(image, (left, top, side - width - left, side - height - top))


def build_model(pretrained=False):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != SCHEMA_VERSION
        or checkpoint.get("architecture") != "mobilenet_v2"
        or checkpoint.get("classes") != list(CLASSES)
        or checkpoint.get("image_size") != IMAGE_SIZE
    ):
        raise ValueError("Incompatible checkpoint. Train using this project's train.py.")
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).requires_grad_(False).eval(), checkpoint.get("evaluation")
