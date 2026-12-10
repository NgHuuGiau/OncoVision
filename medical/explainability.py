from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.hooks import RemovableHandle

from medical.cnn_classifier import MedicalCNNClassifierWrapper, _load_image_as_tensor

DeviceLike: TypeAlias = str | torch.device | None

class GradCAMError(Exception):
    pass


class GradCAMUnsupportedError(GradCAMError):
    pass


_SUPPORTED_BACKBONES: tuple[str, ...] = (
    "resnet18", "resnet50",
    "efficientnet_b0", "efficientnet_b2", "efficientnet_b3",
    "convnext_tiny",
    "swin_t", "swin_s", "swin_b",
    "vit_b_16", "vit_l_16", "vit_h_14",
)


def _get_target_conv_layer(model: nn.Module, backbone_name: str) -> nn.Module:
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        raise GradCAMUnsupportedError("Mô hình không có thuộc tính 'backbone'.")
    if backbone_name in {"resnet18", "resnet50"}:
        return backbone.layer4
    elif backbone_name in {"efficientnet_b0", "efficientnet_b2", "efficientnet_b3"} or backbone_name == "convnext_tiny":
        return backbone.features[-1]
    elif backbone_name.startswith("swin_"):
        # timm Swin models have `layers` attribute with blocks
        # Return the last block's norm2 (after attention) for 4D-like features
        if hasattr(backbone, "layers"):
            last_layer = backbone.layers[-1]
            if hasattr(last_layer, "blocks") and len(last_layer.blocks) > 0:
                # Return the last block's output (after mlp)
                return last_layer.blocks[-1]
        # Fallback
        if hasattr(backbone, "features"):
            return backbone.features[-1]
        raise GradCAMUnsupportedError(f"Không tìm thấy layer phù hợp cho Swin backbone: {backbone_name}")
    elif backbone_name.startswith("vit_"):
        # timm ViT models have `blocks` attribute
        # Return the last block's norm2 (after attention) for 4D-like features
        if hasattr(backbone, "blocks"):
            return backbone.blocks[-1]
        # Fallback for older timm versions with encoder.layers
        if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
            return backbone.encoder.layers[-1]
        raise GradCAMUnsupportedError(f"Không tìm thấy layer phù hợp cho ViT backbone: {backbone_name}")
    raise GradCAMUnsupportedError(f"Backbone '{backbone_name}' không hỗ trợ Grad-CAM.")


def _jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    x = 4.0 * np.clip(heatmap, 0.0, 1.0)
    r = np.clip(np.minimum(x - 1.5, -x + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(x - 0.5, -x + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(x + 0.5, -x + 2.5), 0.0, 1.0)
    cmap = np.stack([r, g, b], axis=-1)
    return (cmap * 255.0).astype(np.uint8)


def _resize_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = heatmap.shape
    if (h, w) == size:
        return heatmap
    tensor = torch.from_numpy(heatmap).to(torch.float32).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    return resized.squeeze().numpy()


@dataclass(frozen=True)
class GradCAMResult:
    label: str
    confidence: float
    heatmap: np.ndarray
    overlay: np.ndarray


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module, device: DeviceLike = None) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle: RemovableHandle | None = target_layer.register_forward_hook(self._forward_hook)
        self._backward_handle: RemovableHandle | None = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...] | torch.Tensor, output: tuple[torch.Tensor, ...] | torch.Tensor) -> None:
        if isinstance(output, tuple):
            if not output:
                return
            output = output[0]
        self.activations = output.detach()

    def _backward_hook(self, module: nn.Module, grad_input: tuple[torch.Tensor, ...] | torch.Tensor, grad_output: tuple[torch.Tensor, ...] | torch.Tensor) -> None:
        if isinstance(grad_output, tuple):
            if not grad_output:
                return
            grad_output = grad_output[0]
        self.gradients = grad_output.detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        x = input_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dtype == torch.float32 and next(self.model.parameters()).dtype == torch.float16:
            x = x.half()
        self.model.zero_grad(set_to_none=True)
        output = self.model(x)
        if self.activations is None:
            raise GradCAMError("Chua co dac trung hoac gradient.")
        if class_idx < 0 or class_idx >= output.shape[1]:
            raise GradCAMError(f"class_idx {class_idx} nam ngoai pham vi.")
        score = output[0, class_idx]
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)
        activations = self.activations
        gradients = self.gradients
        if activations is None or gradients is None:
            raise GradCAMError("Chua co dac trung hoac gradient.")
        
        # Handle 3D activations from ViT/Swin (B, N, C) where N = num_patches + 1 (CLS)
        # Reshape to 4D (B, C, H, W) for GradCAM computation
        if activations.dim() == 3:
            # activations: (B, N, C) -> remove CLS token -> (B, N-1, C) -> reshape to (B, C, H, W)
            batch_size, num_tokens, channels = activations.shape
            # Remove CLS token (first token)
            patch_activations = activations[:, 1:, :]  # (B, N-1, C)
            patch_gradients = gradients[:, 1:, :] if gradients.dim() == 3 else gradients
            # Calculate H, W from number of patches (assume square)
            num_patches = patch_activations.shape[1]
            h = w = int(num_patches ** 0.5)
            if h * w != num_patches:
                # Non-square, use approximate
                h = int(num_patches ** 0.5)
                w = (num_patches + h - 1) // h
            # Reshape to (B, C, H, W)
            activations = patch_activations.transpose(1, 2).reshape(batch_size, channels, h, w)
            if patch_gradients.dim() == 3:
                gradients = patch_gradients.transpose(1, 2).reshape(batch_size, channels, h, w)
        
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam_tensor = (weights * activations).sum(dim=1, keepdim=True)
        cam_tensor = torch.relu(cam_tensor)
        cam_tensor = F.interpolate(cam_tensor, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        cam = cam_tensor.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        self.model.zero_grad(set_to_none=True)
        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        if self._forward_handle is not None:
            self._forward_handle.remove()
        if self._backward_handle is not None:
            self._backward_handle.remove()
        self._forward_handle = None
        self._backward_handle = None

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass


class GradCAMPlusPlus(GradCAM):
    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        x = input_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        self.model.zero_grad(set_to_none=True)
        output = self.model(x)
        score = output[0, class_idx]
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)
        activations = self.activations
        gradients = self.gradients
        if activations is None or gradients is None:
            raise GradCAMError("Chua co dac trung hoac gradient.")
        
        # Handle 3D activations from ViT/Swin (B, N, C) where N = num_patches + 1 (CLS)
        if activations.dim() == 3:
            batch_size, num_tokens, channels = activations.shape
            patch_activations = activations[:, 1:, :]
            patch_gradients = gradients[:, 1:, :] if gradients.dim() == 3 else gradients
            num_patches = patch_activations.shape[1]
            h = w = int(num_patches ** 0.5)
            if h * w != num_patches:
                h = int(num_patches ** 0.5)
                w = (num_patches + h - 1) // h
            activations = patch_activations.transpose(1, 2).reshape(batch_size, channels, h, w)
            if patch_gradients.dim() == 3:
                gradients = patch_gradients.transpose(1, 2).reshape(batch_size, channels, h, w)
        
        grads_power_2 = gradients ** 2
        grads_power_3 = grads_power_2 * gradients
        sum_activations = (activations * grads_power_2).sum(dim=(2, 3), keepdim=True) + 1e-6
        alpha = grads_power_2 / (2 * grads_power_2 + sum_activations * grads_power_3 + 1e-6)
        weights = alpha * torch.relu(gradients)
        cam_tensor = (weights * activations).sum(dim=1, keepdim=True)
        cam_tensor = torch.relu(cam_tensor)
        cam_tensor = F.interpolate(cam_tensor, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        cam = cam_tensor.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        self.model.zero_grad(set_to_none=True)
        return cam.astype(np.float32)


class EigenCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module, device: DeviceLike = None) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.activations: torch.Tensor | None = None
        self._handle: RemovableHandle | None = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        x = input_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        with torch.no_grad():
            _ = self.model(x)
        if self.activations is None:
            raise GradCAMError("Chua co activations.")
        acts = self.activations.squeeze(0).cpu().numpy()
        
        # Handle 3D activations from ViT/Swin (N, C) where N = num_patches + 1 (CLS)
        if acts.ndim == 2:
            # Remove CLS token
            acts = acts[1:, :]  # (N-1, C)
            num_patches = acts.shape[0]
            h = w = int(num_patches ** 0.5)
            if h * w != num_patches:
                h = int(num_patches ** 0.5)
                w = (num_patches + h - 1) // h
            # Reshape to (H, W, C) then transpose to (C, H, W)
            acts = acts.reshape(h, w, acts.shape[1]).transpose(2, 0, 1)
        
        reshaped = acts.reshape(acts.shape[0], -1)
        reshaped = reshaped - reshaped.mean(axis=1, keepdims=True)
        _, _, Vt = np.linalg.svd(reshaped, full_matrices=False)
        principal = Vt[0].reshape(acts.shape[1], acts.shape[2])
        cam = np.maximum(principal, 0)
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        cam = _resize_heatmap(cam, (x.shape[3], x.shape[2]))
        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass


class ScoreCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module, device: DeviceLike = None) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.activations: torch.Tensor | None = None
        self._handle: RemovableHandle | None = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        x = input_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        with torch.no_grad():
            base_output = self.model(x)
            base_score = torch.softmax(base_output, dim=1)[0, class_idx].item()
        if self.activations is None:
            raise GradCAMError("Chua co activations.")
        acts = self.activations.squeeze(0)
        
        # Handle 3D activations from ViT/Swin (N, C) where N = num_patches + 1 (CLS)
        if acts.dim() == 2:
            # Remove CLS token
            acts = acts[1:, :]  # (N-1, C)
            num_patches = acts.shape[0]
            h = w = int(num_patches ** 0.5)
            if h * w != num_patches:
                h = int(num_patches ** 0.5)
                w = (num_patches + h - 1) // h
            # Reshape to (H, W, C) then permute to (C, H, W) for interpolation
            acts = acts.reshape(h, w, acts.shape[1]).permute(2, 0, 1)
            acts = acts.to(self.device)
        
        cams = []
        for i in range(acts.shape[0]):
            mask = torch.sigmoid(acts[i].unsqueeze(0).unsqueeze(0))
            mask = F.interpolate(mask, size=x.shape[2:], mode="bilinear", align_corners=False)
            masked = x * mask
            with torch.no_grad():
                out = self.model(masked)
                score = torch.softmax(out, dim=1)[0, class_idx].item()
            cams.append(max(0.0, score - base_score) * acts[i].cpu().numpy())
        if not cams:
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)
        cam = np.mean(cams, axis=0)
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass


class AttentionRollout:
    def __init__(self, model: nn.Module, device: DeviceLike = None) -> None:
        self.model = model
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.attentions: list[torch.Tensor] = []
        self._handles: list[RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        for module in self.model.modules():
            if isinstance(module, nn.MultiheadAttention):
                self._handles.append(module.register_forward_hook(self._attention_hook))

    def _attention_hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        _, attn_weights = output
        self.attentions.append(attn_weights.detach())

    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        self.attentions = []
        x = input_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        with torch.no_grad():
            _ = self.model(x)
        if not self.attentions:
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)
        # Attention weights shape: (batch, heads, seq_len, seq_len)
        # Average over heads
        rollout = self.attentions[0].mean(dim=1)  # (batch, seq_len, seq_len)
        for attn in self.attentions[1:]:
            attn_mean = attn.mean(dim=1)
            rollout = rollout @ attn_mean
        # rollout shape: (batch, seq_len, seq_len)
        # Take attention from CLS token to all patches (first row, excluding CLS)
        rollout = rollout[0, 0, 1:]  # (seq_len - 1,)
        num_patches = rollout.shape[0]
        # Reshape to 2D grid (handle non-square patches)
        h = w = int(num_patches ** 0.5)
        if h * w != num_patches:
            h = int(num_patches ** 0.5)
            w = (num_patches + h - 1) // h
            # Pad if needed
            if h * w > num_patches:
                rollout = torch.cat([rollout, torch.zeros(h * w - num_patches, device=rollout.device)])
        rollout_np = rollout.reshape(h, w).cpu().numpy()
        if rollout_np.max() > rollout_np.min():
            rollout_np = (rollout_np - rollout_np.min()) / (rollout_np.max() - rollout_np.min())
        rollout_np = _resize_heatmap(rollout_np, (x.shape[3], x.shape[2]))
        return rollout_np.astype(np.float32)

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def generate_gradcam_overlay(image: np.ndarray, heatmap: np.ndarray, *, alpha: float = 0.5, colormap: str = "jet") -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Anh dau vao phai co kich thuoc (H, W, 3).")
    if heatmap.ndim != 2:
        raise ValueError("Heatmap phai co kich thuoc (H, W).")
    h, w = image.shape[:2]
    if heatmap.shape != (h, w):
        heatmap = _resize_heatmap(heatmap, (w, h))
    if colormap == "jet":
        colored = _jet_colormap(heatmap)
    else:
        raise ValueError(f"Colormap '{colormap}' chưa được hỗ trợ.")
    base: np.ndarray = image.astype(np.float32)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    overlay = (alpha * colored.astype(np.float32) + (1.0 - alpha) * base).astype(np.uint8)
    return overlay


def _load_raw_rgb(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = arr[:, :, ::-1]
        return arr.astype(np.uint8)
    from PIL import Image, ImageOps
    with Image.open(source) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
        return np.array(img, dtype=np.uint8)


_TTA_SPECS: tuple[tuple[str, Callable[[torch.Tensor], torch.Tensor], Callable[[np.ndarray], np.ndarray]], ...] = (
    ("identity", lambda x: x, lambda h: h),
    ("hflip", lambda x: torch.flip(x, dims=[3]), lambda h: np.flip(h, axis=1)),
    ("vflip", lambda x: torch.flip(x, dims=[2]), lambda h: np.flip(h, axis=0)),
    ("roll_w", lambda x: torch.roll(x, shifts=10, dims=[3]), lambda h: np.roll(h, shift=-10, axis=1)),
    ("roll_h", lambda x: torch.roll(x, shifts=10, dims=[2]), lambda h: np.roll(h, shift=-10, axis=0)),
)


class MedicalGradCAMExplainer:
    def __init__(
        self,
        wrapper: MedicalCNNClassifierWrapper,
        image_size: int = 320,
        device: DeviceLike = None,
        interpolation: str = "bilinear",
    ) -> None:
        self.wrapper = wrapper
        self.image_size = image_size
        self.interpolation = interpolation
        self.device = device or wrapper.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gradcam: GradCAM | None = None
        self.gradcam_pp: GradCAMPlusPlus | None = None
        self.eigen_cam: EigenCAM | None = None
        self.score_cam: ScoreCAM | None = None
        self.attention_rollout: AttentionRollout | None = None
        self.unsupported_reason: str | None = None
        self._build_explainers()

    def _build_explainers(self) -> None:
        try:
            model = self.wrapper.model
            backbone_name = getattr(model, "backbone_name", None)
            if backbone_name is None or backbone_name not in _SUPPORTED_BACKBONES:
                raise GradCAMUnsupportedError(f"Backbone '{backbone_name}' không nằm trong danh sách hỗ trợ.")
            target_layer = _get_target_conv_layer(model, backbone_name)
            self.gradcam = GradCAM(model, target_layer, device=self.device)
            self.gradcam_pp = GradCAMPlusPlus(model, target_layer, device=self.device)
            self.eigen_cam = EigenCAM(model, target_layer, device=self.device)
            try:
                self.score_cam = ScoreCAM(model, target_layer, device=self.device)
            except Exception:
                self.score_cam = None
            if backbone_name.startswith(("swin_", "vit_")):
                self.attention_rollout = AttentionRollout(model, device=self.device)
        except GradCAMUnsupportedError as exc:
            self.unsupported_reason = str(exc)

    @property
    def is_supported(self) -> bool:
        return self.gradcam is not None

    def explain(self, image: str | Path | np.ndarray, top_k: int = 1, *, tta: bool = False, alpha: float = 0.5, methods: list[str] | None = None) -> list[GradCAMResult]:
        raw_image = _load_raw_rgb(image)
        h, w = raw_image.shape[:2]
        preds = self.wrapper.predict(image, top_k=max(1, top_k), tta=tta)
        class_labels: Sequence[str] = self.wrapper.class_labels
        probabilities = preds[0]["probabilities"]
        probs_vec = np.array([float(probabilities[label]) for label in class_labels], dtype=np.float32)
        top_indices = np.argsort(-probs_vec)[: max(1, top_k)]
        input_tensor = _load_image_as_tensor(
            image, image_size=self.image_size, assume_bgr=True, interpolation=self.interpolation
        )
        input_tensor = input_tensor.unsqueeze(0).to(self.device)
        model_is_fp16 = next(self.wrapper.model.parameters()).dtype == torch.float16
        if model_is_fp16:
            input_tensor = input_tensor.half()
        methods = methods or ["gradcam"]
        results = []
        for idx in top_indices:
            idx_int = int(idx)
            heatmap = np.zeros((h, w), dtype=np.float32)
            if "gradcam" in methods and self.gradcam is not None:
                heatmap = self.gradcam.generate(input_tensor, idx_int)
            elif "gradcam_pp" in methods and self.gradcam_pp is not None:
                heatmap = self.gradcam_pp.generate(input_tensor, idx_int)
            if "eigen_cam" in methods and self.eigen_cam is not None:
                heatmap = self.eigen_cam.generate(input_tensor)
            if "score_cam" in methods and self.score_cam is not None:
                heatmap = self.score_cam.generate(input_tensor, idx_int)
            if "attention_rollout" in methods and self.attention_rollout is not None:
                heatmap = self.attention_rollout.generate(input_tensor)
            if heatmap.shape != (h, w):
                heatmap = _resize_heatmap(heatmap, (w, h))
            overlay = generate_gradcam_overlay(raw_image, heatmap, alpha=alpha)
            label = class_labels[idx_int]
            confidence = float(probs_vec[idx_int])
            results.append(GradCAMResult(label=label, confidence=confidence, heatmap=heatmap, overlay=overlay))
        return results

    def remove_hooks(self) -> None:
        if self.gradcam is not None:
            self.gradcam.remove_hooks()
        if self.gradcam_pp is not None:
            self.gradcam_pp.remove_hooks()
        if self.eigen_cam is not None:
            self.eigen_cam.remove_hooks()
        if self.score_cam is not None:
            self.score_cam.remove_hooks()
        if self.attention_rollout is not None:
            self.attention_rollout.remove_hooks()


__all__ = [
    "AttentionRollout",
    "EigenCAM",
    "GradCAM",
    "GradCAMError",
    "GradCAMPlusPlus",
    "GradCAMResult",
    "GradCAMUnsupportedError",
    "MedicalGradCAMExplainer",
    "ScoreCAM",
    "_get_target_conv_layer",
    "_jet_colormap",
    "_resize_heatmap",
    "generate_gradcam_overlay",
]
