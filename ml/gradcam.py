"""Grad-CAM for the severity CNN (milestone 5 explainability).

Grad-CAM ("Gradient-weighted Class Activation Mapping") answers *where* the
network looked when it chose a grade: it takes the gradients of the winning
class score with respect to the last convolutional feature map, averages them
per channel to get channel weights, and produces a weighted sum that is
ReLU'd and normalised to 0..1.

The resulting grid is what the adjuster dashboard paints over the claim photo,
so a human can check the grade against the pixels that caused it.
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:  # torch is only needed for training/serving, not for the pure unit tests
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - import guard
    torch = None
    F = None


class GradCAM:
    """Grad-CAM over a chosen convolutional layer of a torch model."""

    def __init__(self, model: Any, target_layer: Any):
        if torch is None:  # pragma: no cover - import guard
            raise RuntimeError("Grad-CAM requires PyTorch: pip install -r ml/requirements.txt")
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, _module, _inputs, output):
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def __call__(self, image_tensor, class_index: int | None = None) -> np.ndarray:
        """Return a normalised 2-D heatmap for one image tensor (1, C, H, W)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[0, class_index]
        score.backward(retain_graph=True)

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        peak = float(cam.max())
        return cam / peak if peak > 0 else cam

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


def downsample_heatmap(cam: np.ndarray, cols: int = 28, rows: int = 20) -> dict:
    """Compress a dense heatmap into the coarse grid the web overlay renders."""
    if cam.size == 0:
        return {"cols": cols, "rows": rows, "values": [0.0] * (cols * rows)}
    height, width = cam.shape
    values: list[float] = []
    for row in range(rows):
        y0, y1 = int(row * height / rows), max(int((row + 1) * height / rows), int(row * height / rows) + 1)
        for col in range(cols):
            x0, x1 = int(col * width / cols), max(int((col + 1) * width / cols), int(col * width / cols) + 1)
            patch = cam[y0:y1, x0:x1]
            values.append(round(float(patch.mean()) if patch.size else 0.0, 4))
    return {"cols": cols, "rows": rows, "values": values}


def overlay_png(cam: np.ndarray, image_path: str, out_path: str, alpha: float = 0.45) -> str:
    """Write a Grad-CAM overlay PNG for the model card / claim evidence pack."""
    from PIL import Image

    base = Image.open(image_path).convert("RGB")
    heat = Image.fromarray((cam * 255).astype("uint8")).resize(base.size, Image.BILINEAR)
    heat_rgb = Image.merge("RGB", (heat, heat.point(lambda v: int(v * 0.35)), Image.new("L", base.size, 0)))
    Image.blend(base, heat_rgb, alpha).save(out_path)
    return out_path
