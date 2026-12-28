from __future__ import annotations

import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from medical.model_cache import cache_error, get_cached_error
from medical.network_policy import resolve_pretrained

logger = logging.getLogger(__name__)

# Allow trusted local checkpoint classes for PyTorch 2.6+ weights_only loading
try:
    from ultralytics.nn.tasks import ClassificationModel
    torch.serialization.add_safe_globals([ClassificationModel])
except Exception:
    pass


class _CerviGuardBackbone(nn.Module):
    """CerviGuard colposcopy CNN truc quan (smartclover/cerviguard_lesion): tra ve dac trung 128 chieu.

    Khoa state_dict khop upstream: conv_layers.* (Conv-BN-ReLU-MaxPool x4) + fc_layers.*.
    """

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for out_ch in (32, 64, 128, 256):
            layers.extend([nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)])
            in_ch = out_ch
        self.conv_layers = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc_layers = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(self.conv_layers(x)).flatten(1)
        return self.fc_layers(x)


def _build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:  # type: ignore[attr-defined,union-attr,index,assignment,no-redef,operator]
    if name == "cerviguard":
        model = _CerviGuardBackbone()
        feature_size = 128
    elif name.startswith("timm:"):
        import timm
        timm_name = name.split("timm:", 1)[1]
        model = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        feature_size = model.num_features
        model.reset_classifier(0)  # type: ignore[operator]
    elif name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.fc.in_features  # type: ignore[union-attr]
        model.fc = nn.Identity()  # type: ignore[union-attr]
    elif name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.fc.in_features  # type: ignore[union-attr]
        model.fc = nn.Identity()  # type: ignore[union-attr]
    elif name == "resnet152":
        from torchvision.models import resnet152

        model = resnet152(weights=None)  # type: ignore[assignment]
        feature_size = model.fc.in_features  # type: ignore[union-attr]
        model.fc = nn.Identity()  # type: ignore[union-attr]
    elif name == "resnet34":
        from torchvision.models import ResNet34_Weights, resnet34

        model = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.fc.in_features  # type: ignore[union-attr]
        model.fc = nn.Identity()  # type: ignore[union-attr]
    elif name == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.classifier[2].in_features  # type: ignore[index,union-attr]
        model.classifier = nn.Identity()  # type: ignore[union-attr]
    elif name == "efficientnet_b0":
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.classifier[1].in_features  # type: ignore[index,union-attr]
        model.classifier = nn.Identity()  # type: ignore[union-attr]
    elif name == "densenet121":
        from torchvision.models import DenseNet121_Weights, densenet121

        model = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)  # type: ignore[assignment]
        feature_size = model.classifier.in_features  # type: ignore[union-attr]
        model.classifier = nn.Identity()  # type: ignore[union-attr]
    elif name.startswith("vit"):
        import timm
        # Support vit_base_patch16_224, vit_large_patch16_224, etc.
        timm_name = name if name.startswith("timm:") else f"timm:{name}"
        vit_model: nn.Module = timm.create_model(timm_name.replace("timm:", ""), pretrained=pretrained, num_classes=0)
        feature_size = vit_model.num_features
        vit_model.reset_classifier(0)  # type: ignore[operator]
        model = vit_model
    elif name.startswith("swin"):
        import timm
        timm_name = name if name.startswith("timm:") else f"timm:{name}"
        swin_model: nn.Module = timm.create_model(timm_name.replace("timm:", ""), pretrained=pretrained, num_classes=0)
        feature_size = swin_model.num_features
        swin_model.reset_classifier(0)  # type: ignore[operator]
        model = swin_model
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    return model, feature_size  # type: ignore[return-value]


class MedicalCNNClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout: float = 0.3,
        head: str = "mlp",
        hidden_size: int | tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes
        self.dropout = dropout
        self.head = head
        self.backbone, feature_size = _build_backbone(
            backbone,
            resolve_pretrained(pretrained, context=f"cnn:{backbone}"),
        )
        self.classifier: nn.Module
        if head == "linear":
            # Head ngoài (checkpoint bên thứ ba) chỉ có 1 lớp Linear trên đặc trưng backbone.
            self.classifier = nn.Linear(feature_size, num_classes)
        elif head == "ln_linear":
            # LayerNorm + Linear (HF ConvNeXt head): LN sau pooling, không gập được vào Linear.
            self.classifier = nn.Sequential(
                nn.LayerNorm(feature_size),
                nn.Linear(feature_size, num_classes),
            )
        elif head == "mlp2":
            # Hai lớp ẩn: Linear->ReLU->Dropout->Linear->ReLU->Linear (checkpoint mammogram e-mny).
            h1, h2 = hidden_size if isinstance(hidden_size, tuple) else (512, 256)
            # Index Linear tại 0/3/5 khớp fc.* của checkpoint gốc (eval: Dropout là identity).
            self.classifier = nn.Sequential(
                nn.Linear(feature_size, h1),
                nn.ReLU(),
                nn.Dropout(p=dropout),
                nn.Linear(h1, h2),
                nn.ReLU(),
                nn.Linear(h2, num_classes),
            )
        else:
            hidden_size = hidden_size or max(64, feature_size // 2)
            self.classifier = nn.Sequential(
                nn.LayerNorm(feature_size),
                nn.Linear(feature_size, hidden_size),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(hidden_size, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.mean(dim=(-2, -1)) if features.dim() == 4 else features.flatten(start_dim=1)
        return self.classifier(features)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.inference_mode():
            return torch.softmax(self(x), dim=1)


def _build_base_transform(image_size: int, interpolation: str = "bilinear") -> transforms.Compose:
    mode = InterpolationMode.BICUBIC if interpolation == "bicubic" else InterpolationMode.BILINEAR
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=mode),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _load_image_as_tensor(
    source: str | Path | np.ndarray,
    image_size: int = 320,
    *,
    assume_bgr: bool = True,
    interpolation: str = "bilinear",
) -> torch.Tensor:
    image: Image.Image
    if isinstance(source, np.ndarray):
        image_array: np.ndarray = source
        if image_array.ndim == 2:
            image_array = np.stack([image_array] * 3, axis=-1)
        elif image_array.ndim == 3 and image_array.shape[-1] == 3 and assume_bgr:
            image_array = image_array[:, :, ::-1]
        image = Image.fromarray(image_array.astype(np.uint8), mode="RGB")
    else:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    return _build_base_transform(image_size, interpolation)(image)


class MedicalCNNClassifierWrapper:
    def __init__(
        self,
        model: MedicalCNNClassifier,
        class_labels: tuple[str, ...],
        device: str | None = None,
        temperature: float = 1.0,
        image_size: int = 320,
        interpolation: str = "bilinear",
    ) -> None:
        self.model = model
        self.class_labels = class_labels
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError(f"Temperature phải lớn hơn 0, nhận được {self.temperature}")
        self.image_size = int(image_size)
        self.interpolation = interpolation
        self.model.to(self.device).eval()
        self._use_fp16 = self.device.type == "cuda"
        if self._use_fp16:
            self.model.half()

    @torch.inference_mode()
    def predict(
        self,
        source: str | Path | np.ndarray,
        *,
        top_k: int = 3,
        tta: bool = False,
    ) -> list[dict[str, Any]]:
        if tta:
            probs = self._predict_with_tta(source)
        else:
            tensor = _load_image_as_tensor(
                source, image_size=self.image_size, assume_bgr=True, interpolation=self.interpolation
            ).unsqueeze(0).to(self.device)
            if self._use_fp16:
                tensor = tensor.half()
            probs = self.model.predict_proba(tensor).cpu().numpy()[0]
        probs = self._apply_temperature(probs)
        if not np.all(np.isfinite(probs)) and self._use_fp16:
            # FP16 tràn số gây NaN trên một số checkpoint (vd prostate/mri):
            # chuyển FP32 và tính lại một lượt thường để không phát nhãn bừa.
            self.model.float()
            self._use_fp16 = False
            tensor = _load_image_as_tensor(
                source, image_size=self.image_size, assume_bgr=True, interpolation=self.interpolation
            ).unsqueeze(0).to(self.device)
            probs = self._apply_temperature(self.model.predict_proba(tensor).cpu().numpy()[0])
        ranked = np.argsort(-probs)[: max(1, top_k)]
        return [
            {
                "label": self.class_labels[index],
                "confidence": float(probs[index]),
                "probabilities": {label: float(probs[i]) for i, label in enumerate(self.class_labels)},
            }
            for index in ranked
        ]

    def explain(
        self,
        source: str | Path | np.ndarray,
        *,
        top_k: int = 1,
        tta: bool = False,
        alpha: float = 0.5,
    ) -> list[dict[str, Any]]:
        try:
            from medical.explainability import MedicalGradCAMExplainer

            explainer = MedicalGradCAMExplainer(
                self, image_size=self.image_size, device=self.device, interpolation=self.interpolation
            )
            return [
                {"label": item.label, "confidence": item.confidence, "heatmap": item.heatmap, "overlay": item.overlay}
                for item in explainer.explain(source, top_k=top_k, tta=tta, alpha=alpha)
            ]
        except Exception:
            logger.warning("Không thể tạo Grad-CAM cho ảnh này.", exc_info=True)
            return []

    def _predict_with_tta(self, source: str | Path | np.ndarray) -> np.ndarray:
        tensor = _load_image_as_tensor(
            source, image_size=self.image_size, assume_bgr=True, interpolation=self.interpolation
        ).unsqueeze(0).to(self.device)
        operations = (
            lambda x: x,
            lambda x: torch.flip(x, dims=[3]),
            lambda x: torch.flip(x, dims=[2]),
            lambda x: torch.roll(x, shifts=10, dims=[3]),
            lambda x: torch.roll(x, shifts=10, dims=[2]),
        )
        predictions = []
        for operation in operations:
            augmented = operation(tensor)
            if self._use_fp16:
                augmented = augmented.half()
            predictions.append(self.model.predict_proba(augmented).cpu().numpy()[0])
        return np.mean(predictions, axis=0)

    def _apply_temperature(self, probs: np.ndarray) -> np.ndarray:
        if self.temperature <= 0:
            raise ValueError(f"Temperature phải lớn hơn 0, nhận được {self.temperature}")
        if self.temperature == 1.0:
            return probs
        logits = np.log(np.clip(probs, 1e-8, 1.0)) / self.temperature
        values = np.exp(logits - np.max(logits))
        return values / np.sum(values)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> MedicalCNNClassifierWrapper:
        logger.info("Dang nap model suy luan tu %s", path)
        
        # Check cache for previous failures to avoid repeated attempts
        cached_error = get_cached_error(str(path))
        if cached_error:
            raise RuntimeError(f"Model load blocked (cached): {cached_error}")

        # Security: use weights_only=True to prevent arbitrary code execution via pickle
        # Fall back to weights_only=False only for trusted local checkpoints
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, TypeError) as e:
            # Check if file is in our trusted models directory
            trusted_dirs = [
                Path("models/pretrained").resolve(),
                Path("cancers").resolve(),
            ]
            source_path = Path(path).resolve()
            is_trusted = any(source_path.is_relative_to(d) for d in trusted_dirs if d.exists())
            
            if not is_trusted or os.environ.get("ONCOVISION_ALLOW_UNSAFE_CHECKPOINT") != "1":
                raise RuntimeError(
                    f"Checkpoint {path} chỉ nạp được bằng weights_only=True. Nếu đây là checkpoint "
                    f"legacy local đáng tin cậy, đặt ONCOVISION_ALLOW_UNSAFE_CHECKPOINT=1 để cho phép."
                ) from e
            
            # Trusted local file + explicit opt-in - log warning and load with weights_only=False
            logger.warning("Loading trusted checkpoint with weights_only=False: %s (reason: %s)", path, e)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            # Format 1: OncoVision native format (model_state_dict + class_labels + num_classes)
            if "model_state_dict" in checkpoint and "class_labels" in checkpoint and "num_classes" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
                class_labels = checkpoint["class_labels"]
                num_classes = checkpoint["num_classes"]
                backbone_meta = checkpoint.get("backbone", "resnet50")
                dropout = checkpoint.get("dropout", 0.3)
                head_meta = checkpoint.get("head", "mlp")
                image_size = int(checkpoint.get("image_size", 320))
                interpolation = checkpoint.get("interpolation", "bilinear")
                temperature = checkpoint.get("temperature", 1.0)

                # Auto-detect actual backbone from state_dict keys (ignore potentially wrong metadata)
                backbone, head = cls._detect_backbone_and_head(list(state_dict.keys()), num_classes, backbone_meta, head_meta)

                # Add backbone. prefix if missing (raw backbone format)
                if not any(k.startswith("backbone.") for k in state_dict):
                    state_dict = cls._add_backbone_prefix(state_dict, head)
                    logger.info("Da them backbone. prefix cho %s (backbone=%s, head=%s)", path, backbone, head)

            # Format 2: External format with state_dict + class_names
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                class_labels = checkpoint.get("class_labels") or checkpoint.get("class_names")
                if class_labels is None:
                    raise ValueError("Checkpoint thieu class_labels/class_names")
                num_classes = len(class_labels)
                backbone_meta = checkpoint.get("backbone", "resnet50")
                head_meta = checkpoint.get("head", "mlp")
                dropout = checkpoint.get("dropout", 0.3)
                image_size = int(checkpoint.get("image_size", 320))
                interpolation = checkpoint.get("interpolation", "bilinear")
                temperature = checkpoint.get("temperature", 1.0)

                backbone, head = cls._detect_backbone_and_head(list(state_dict.keys()), num_classes, backbone_meta, head_meta)

                if not any(k.startswith("backbone.") for k in state_dict):
                    state_dict = cls._add_backbone_prefix(state_dict, head)
                    logger.info("Da them backbone. prefix cho %s (backbone=%s, head=%s)", path, backbone, head)

            # Format 1 (incomplete): có model_state_dict + class_labels nhưng thiếu num_classes
            elif "model_state_dict" in checkpoint and "class_labels" in checkpoint:
                raise ValueError("Checkpoint Format 1 thiếu num_classes")
            # Format 2 duplicate (should not reach here due to elif above)
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                class_labels = checkpoint.get("class_labels") or checkpoint.get("class_names")
                if class_labels is None:
                    raise ValueError("Checkpoint thieu class_labels/class_names")
                num_classes = len(class_labels)
                backbone_meta = checkpoint.get("backbone", "resnet50")
                head_meta = checkpoint.get("head", "mlp")
                dropout = checkpoint.get("dropout", 0.3)
                image_size = int(checkpoint.get("image_size", 320))
                interpolation = checkpoint.get("interpolation", "bilinear")
                temperature = checkpoint.get("temperature", 1.0)

                backbone, head = cls._detect_backbone_and_head(list(state_dict.keys()), num_classes, backbone_meta, head_meta)

                if not any(k.startswith("backbone.") for k in state_dict):
                    state_dict = cls._add_backbone_prefix(state_dict, head)
                    logger.info("Da them backbone. prefix cho %s (backbone=%s, head=%s)", path, backbone, head)

            # Format 3: Raw state_dict (no wrapper)
            else:
                state_dict = checkpoint
                class_labels = checkpoint.get("class_labels") or checkpoint.get("class_names")
                if class_labels is None:
                    raise ValueError("Checkpoint thieu class_labels/class_names, khong the tu dinh")
                num_classes = len(class_labels)
                backbone_meta = checkpoint.get("backbone", "resnet50")
                head_meta = checkpoint.get("head", "mlp")
                dropout = 0.3
                image_size = 320
                interpolation = "bilinear"
                temperature = 1.0

                backbone, head = cls._detect_backbone_and_head(list(state_dict.keys()), num_classes, backbone_meta, head_meta)

                if not any(k.startswith("backbone.") for k in state_dict):
                    state_dict = cls._add_backbone_prefix(state_dict, head)
                    logger.info("Da them backbone. prefix cho %s (backbone=%s, head=%s)", path, backbone, head)

        else:
            raise TypeError("Checkpoint khong hop le: khong phai dict")

        # Build model with detected backbone and head
        hidden_meta = None
        if isinstance(checkpoint, dict):
            hidden_meta = checkpoint.get("hidden_sizes") or checkpoint.get("hidden_size")
        if hidden_meta is None and head == "mlp2":
            _c0 = state_dict.get("classifier.0.weight")
            _c3 = state_dict.get("classifier.3.weight")
            if _c0 is not None and _c3 is not None:
                hidden_meta = (int(_c0.shape[0]), int(_c3.shape[0]))
        model = MedicalCNNClassifier(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=False,
            dropout=dropout,
            head=head,
            hidden_size=hidden_meta,
        )

        # Remap state_dict keys to match model structure (e.g., backbone.classifier.* -> classifier.*)
        model_keys = set(model.state_dict().keys())
        state_dict = cls._remap_state_dict_for_model(state_dict, model_keys, head)

        # ===== FAIL-CLOSED MECHANISM: Check BEFORE attempting strict load =====
        # Keys that are allowed to be missing/unexpected without blocking the model
        HARMLESS_KEYS = {
            "num_batches_tracked",
            "running_mean",
            "running_var",
        }
        
        def is_harmless(key: str) -> bool:
            return any(h in key for h in HARMLESS_KEYS)

        # ===== ALLOW-LIST: Only certain targets are allowed to load =====
        # Format: {target_key: allowed_modalities} - read from config
        from medical.pipeline import build_default_medical_analyzer_config
        _config = build_default_medical_analyzer_config()
        ALLOWED_MODELS = _config.allowed_models
        
        # Ensure format consistency: convert tuple modality to list if needed
        if isinstance(ALLOWED_MODELS, dict):
            for k, v in ALLOWED_MODELS.items():
                if isinstance(v, tuple):
                    ALLOWED_MODELS[k] = list(v)
        
        # Determine target_key from checkpoint metadata or class_labels
        target_key = None
        if isinstance(checkpoint, dict):
            # Try to get target from checkpoint metadata
            target_key = checkpoint.get("target") or checkpoint.get("cancer_target")
            # Fallback: infer from class_labels
            if target_key is None and class_labels:
                label_str = " ".join(class_labels).lower()
                if "glioma" in label_str or "meningioma" in label_str or "pituitary" in label_str:
                    target_key = "brain"
                elif "normal" in label_str and "dysplastic" in label_str and "squamous_cell_carcinoma" in label_str:
                    target_key = "cervical"
                elif "normal" in label_str and "pdac" in label_str and "neuroendocrine" in label_str:
                    target_key = "pancreas"
                elif "benign" in label_str and "malignant" in label_str and "cyst" in label_str:
                    target_key = "kidney"
                elif "benign" in label_str and "malignant" in label_str:
                    # Could be liver, thyroid - need more specific check
                    pass
        
        # ===== FAIL-CLOSED CHECKS (before strict load) =====
        load_allowed = True
        block_reason = ""
        
        # 1. Check if target is in allow-list
        if target_key and target_key not in ALLOWED_MODELS:
            load_allowed = False
            block_reason = f"Target '{target_key}' not in allow-list (allowed: {list(ALLOWED_MODELS.keys())})"

        # 1b. Check if modality is allowed for this target
        if load_allowed and target_key and target_key in ALLOWED_MODELS:
            allowed_modalities = ALLOWED_MODELS[target_key]
            checkpoint_modality = None
            if isinstance(checkpoint, dict):
                checkpoint_modality = checkpoint.get("modality") or checkpoint.get("cancer_modality")
            if checkpoint_modality and str(checkpoint_modality).lower() not in [str(m).lower() for m in allowed_modalities]:
                load_allowed = False
                block_reason = f"Modality '{checkpoint_modality}' not allowed for target '{target_key}' (allowed: {allowed_modalities})"
        
        # 2. Check missing/unexpected keys by comparing keys (without loading)
        if load_allowed:
            model_keys = set(model.state_dict().keys())
            state_dict_keys = set(state_dict.keys())
            
            missing_keys = model_keys - state_dict_keys
            unexpected_keys = state_dict_keys - model_keys
            
            filtered_missing = [k for k in missing_keys if not is_harmless(k)]
            filtered_unexpected = [k for k in unexpected_keys if not is_harmless(k)]
            
            if filtered_missing or filtered_unexpected:
                load_allowed = False
                block_reason = f"Key mismatch after remap: missing={len(filtered_missing)}, unexpected={len(filtered_unexpected)}"
        
        if not load_allowed:
            logger.error("Model %s BLOCKED: %s", path, block_reason)
            cache_error(str(path), block_reason)
            raise RuntimeError(f"Model load blocked: {block_reason}")
        
        logger.info("Model %s PASSED fail-closed checks", path)

        # ===== NOW attempt strict load (should succeed) =====
        try:
            missing, unexpected = model.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            # Should not reach here if fail-closed worked, but fallback
            logger.error("Model %s strict load failed despite checks: %s", path, e)
            cache_error(str(path), f"Strict load failed: {e}")
            raise

        # Verify that backbone weights were actually loaded
        model_keys = set(model.state_dict().keys())
        backbone_key_count = len([k for k in model_keys if k.startswith("backbone.")])
        backbone_keys_loaded = sum(1 for k in model_keys if k.startswith("backbone.") and model.state_dict()[k] is not None)
        logger.info("Model %s: da nap %d/%d backbone keys (backbone=%s, head=%s)",
                     path, backbone_keys_loaded, backbone_key_count, backbone, head)

        # Fix image_size for swin models (timm swin_tiny requires 224x224)
        if backbone.startswith("swin") and image_size != 224:
            logger.warning("Swin model yeu cau 224x224, sua image_size tu %s -> 224", image_size)
            image_size = 224

        if "image_size" not in (checkpoint if isinstance(checkpoint, dict) else {}):
            logger.warning(
                "Checkpoint %s khong khai bao image_size; mac dinh resize 320px — "
                "sai do phan giai train se lam giam chat luong phan loai.",
                path,
            )

        return cls(
            model,
            tuple(class_labels),
            device=device,
            temperature=temperature,
            image_size=image_size,
            interpolation=interpolation,
        )

    @staticmethod
    def _infer_backbone(keys: list[str]) -> str:
        """Infer backbone architecture from state_dict keys."""
        keys_str = " ".join(keys)
        if "backbone.features" in keys_str or "features.0" in keys_str or "features.1" in keys_str:
            if "classifier.1.weight" in " ".join(keys):
                return "efficientnet_b0"
            return "efficientnet_b0"  # default for features.x pattern
        if "backbone.layer" in " ".join(keys) or "fc.weight" in " ".join(keys):
            return "resnet50"
        if "backbone.stages" in " ".join(keys) or "classifier.2.weight" in " ".join(keys):
            return "convnext_tiny"
        if "backbone.patch_embed" in " ".join(keys) or "blocks." in " ".join(keys):
            return "vit"
        if "encoder." in " ".join(keys) or "decoder." in " ".join(keys):
            return "unet"
        # Default fallback based on common patterns
        if any("features." in k for k in keys):
            return "efficientnet_b0"
        return "resnet50"

    @staticmethod
    def _detect_backbone_and_head(keys: list[str], num_classes: int, backbone_meta: str, head_meta: str) -> tuple[str, str]:
        """Auto-detect actual backbone and head type from state_dict keys.
        
        This is critical because metadata often doesn't match the actual model architecture.
        Returns (backbone, head) tuple.
        """
        keys_str = " ".join(keys)
        has_backbone_prefix = any(k.startswith("backbone.") for k in keys)
        
        # Strip backbone. prefix for pattern detection
        stripped_keys = [k.replace("backbone.", "", 1) if k.startswith("backbone.") else k for k in keys]
        stripped_str = " ".join(stripped_keys)
        
        # Detect backbone type
        backbone = backbone_meta  # default to metadata

        if "conv_layers" in keys_str and "fc_layers" in keys_str:
            backbone = "cerviguard"
            logger.warning("Phat hien CerviGuard custom CNN (conv_layers/fc_layers)")
        
        # --- Custom architecture detection (P0 fix) ---
        
        # Brain Swin: raw format with 'swin.*' + 'classifier.*' (no backbone prefix)
        if not has_backbone_prefix and "swin." in keys_str and "classifier.weight" in keys_str:
            backbone = "swin_tiny_patch4_window7_224"
            logger.warning("Phat hieu brain Swin raw format (swin.* + classifier.*)")
        # Liver/ct: custom swin wrapper 'backbone.swin.*' + 'backbone.classifier.*'
        elif has_backbone_prefix and "backbone.swin." in keys_str:
            _s2 = [int(m.group(1)) for k in keys for m in [re.search(r"layers\.2\.blocks\.(\d+)\.", k)] if m]
            backbone = "swin_base_patch4_window7_224" if (_s2 and max(_s2) >= 17) else "swin_tiny_patch4_window7_224"
            logger.warning("Phat hieu liver/ct custom swin wrapper")
        # Thyroid: custom convnext 'backbone.resnet.*' (metadata says resnet50 but it's convnext)
        elif has_backbone_prefix and "backbone.resnet." in keys_str:
            # Check if it's actually convnext (has embedder pattern)
            if "embedder" in keys_str or "resnet.embedder" in keys_str:
                backbone = "convnext_tiny"
                logger.warning("Phat hieu thyroid custom convnext (metadata sai resnet50)")
            else:
                backbone = "resnet50"
        # Cervical/pap: efficientnet-v2 'backbone.conv_stem.*' + 'backbone.blocks.*' + 'head.*'
        elif has_backbone_prefix and "backbone.conv_stem" in keys_str and "backbone.blocks." in keys_str:
            # Check if there's a separate 'head.*' key (efficientnet-v2 pattern)
            has_head_prefix = any(k.startswith("head.") for k in keys)
            if has_head_prefix:
                backbone = "efficientnet_b0"
                logger.warning("Phat hieu cervical/pap efficientnet-v2 voi head rieng")
            else:
                backbone = "efficientnet_b0"
        elif "denseblock" in stripped_str:
            backbone = "densenet121"
        elif "swin" in stripped_str:
            # Infer Swin variant from stage-2 depth (tiny=6, small=18@96dim differs by embed; base=18).
            _stage2 = [int(m.group(1)) for k in keys for m in [re.search(r"layers\.2\.blocks\.(\d+)\.", k)] if m]
            if _stage2 and max(_stage2) >= 17:
                backbone = "swin_base_patch4_window7_224"
            else:
                backbone = "swin_tiny_patch4_window7_224"
        elif "embeddings" in stripped_str:
            backbone = backbone_meta
        elif "stages" in stripped_str:
            backbone = "convnext_tiny"
        elif "layer_scale" in stripped_str:
            # torchvision ConvNeXt (features.* + layer_scale); khac EfficientNet cung dung features.*
            backbone = "convnext_tiny"
        elif "patch_embed" in stripped_str:
            backbone = backbone_meta if backbone_meta.startswith("vit") else "vit_base_patch16_224"
        elif "conv_stem" in stripped_str and "blocks." in stripped_str or "conv_stem" in stripped_str or ("features.0.0.weight" in stripped_str and "features.0.1.weight" in stripped_str):
            backbone = "efficientnet_b0"
        elif "layer1" in stripped_str or "conv1" in stripped_str:
            # Count backbone keys (stripped of prefix) to distinguish resnet variants
            backbone_key_count = sum(1 for k in stripped_str.split() if k.startswith(("layer", "conv1", "bn1", "maxpool")))
            if len(keys) > 500:
                # ResNet152 state_dict co ~900 tensor, vuot xa ResNet50 (~320)
                backbone = "resnet152"
            elif not has_backbone_prefix:
                if len(keys) <= 130:
                    backbone = "resnet18"
                elif len(keys) <= 230:
                    backbone = "resnet34"
                else:
                    backbone = "resnet50"
            else:
                # With backbone prefix, count stripped backbone keys
                # ResNet18: ~50-70 backbone keys, ResNet34: ~100-140, ResNet50: ~160+
                # But the checkpoint may include classifier head keys, so use higher threshold
                if backbone_key_count <= 150:
                    backbone = "resnet18"
                elif backbone_key_count <= 200:
                    backbone = "resnet34"
                else:
                    backbone = "resnet50"
        elif "features." in stripped_str:
            backbone = "efficientnet_b0"
        
        # Detect head type
        has_fc = "fc.weight" in stripped_str
        has_classifier_1 = "classifier.1.weight" in stripped_str
        has_classifier_4 = "classifier.4.weight" in stripped_str
        # Classifier keys ở cấp cao nhất (không nằm dưới backbone.) = head tuyến tính,
        # bất kể state_dict có backbone. prefix hay không.
        has_top_level_classifier_weight = "classifier.weight" in keys and "classifier.bias" in keys
        has_backbone_classifier_weight = "backbone.classifier.weight" in keys_str and "backbone.classifier.bias" in keys_str
        has_head_prefix = any(k.startswith("head.") for k in keys)
        
        # Distinguish head types:
        # - Linear head: simple classifier.weight + classifier.bias (or fc.weight + fc.bias, or head. prefix)
        #   Also: DenseNet with backbone prefix has backbone.classifier.weight + backbone.classifier.bias
        # - MLP head: multi-layer with classifier.0, classifier.1, classifier.4 pattern
        is_mlp_head = has_classifier_1 and has_classifier_4  # MLP has 3 layers: 0, 1, 4
        is_simple_linear = has_top_level_classifier_weight or has_fc or has_head_prefix or has_backbone_classifier_weight
        
        has_c0 = "classifier.0.weight" in keys
        has_c3 = "classifier.3.weight" in keys
        has_c5 = "classifier.5.weight" in keys
        if has_c0 and has_c3 and has_c5 and not has_classifier_4:
            head = "mlp2"
        elif has_c0 and has_classifier_1 and not has_classifier_4 and not has_c3:
            head = "ln_linear"
        elif is_simple_linear and not is_mlp_head:
            head = "linear"
        else:
            head = "mlp"
        
        if backbone != backbone_meta:
            # Metadata trong checkpoint đã cũ; kiến trúc dò từ state_dict là nguồn đúng.
            logger.info(
                "Backbone metadata='%s' nhưng phát hiện='%s' — dùng backbone phát hiện tự động",
                backbone_meta, backbone
            )
        
        return backbone, head

    @staticmethod
    def _add_backbone_prefix(state_dict: dict, head: str) -> dict:
        """Add backbone. prefix to raw backbone state_dict keys and map classifier keys.
        
        Handles different raw backbone formats:
        - ResNet: conv1, bn1, layer1-5, fc -> backbone.conv1, backbone.bn1, backbone.layer1-5, classifier
        - EfficientNet: features.0.0, classifier -> backbone.features.0.0, classifier
        - DenseNet: features.denseblock1, classifier -> backbone.features.denseblock1, classifier
        - Swin (raw): swin.* + classifier.* -> backbone.swin.* + classifier.*
        """
        new_state_dict = {}
        classifier_keys = set()
        
        # Identify classifier/head keys that should NOT get backbone. prefix
        if head == "linear":
            classifier_patterns = {"fc.weight", "fc.bias", "classifier.weight", "classifier.bias",
                                   "classifier.0.weight", "classifier.0.bias",
                                   "classifier.1.weight", "classifier.1.bias"}
        else:
            classifier_patterns = {"fc.weight", "fc.bias"}
        
        for k, v in state_dict.items():
            is_classifier = k in classifier_patterns
            
            # Already has backbone. prefix — pass through
            if k.startswith("backbone."):
                new_state_dict[k] = v
                continue
            
            # Already has head. prefix — pass through (cervical/pap efficientnet-v2)
            if k.startswith("head."):
                new_state_dict[k] = v
                continue
            
            if is_classifier:
                if head == "linear":
                    if k.startswith("fc."):
                        new_key = k.replace("fc.", "classifier.", 1)
                    elif k == "fc.weight" or k == "fc.bias":
                        new_key = k.replace("fc", "classifier", 1)
                    elif k.startswith("classifier."):
                        new_key = k
                    else:
                        new_key = k
                else:
                    # MLP head: skip old fc keys
                    continue
                classifier_keys.add(new_key)
                new_state_dict[new_key] = v
            else:
                new_state_dict[f"backbone.{k}"] = v
        
        logger.debug("Converted %d keys (%d classifier, %d backbone) with head=%s",
                     len(new_state_dict), len(classifier_keys),
                     len(new_state_dict) - len(classifier_keys), head)
        return new_state_dict

    @staticmethod
    def _remap_state_dict_for_model(state_dict: dict, model_keys: set[str], head: str) -> dict:
        """Remap state_dict keys to match MedicalCNNClassifier model structure.
        
        Handles cases where checkpoint has backbone.classifier.* but model expects classifier.*
        (e.g., DenseNet checkpoints where classifier is part of backbone).
        Also handles custom architectures:
        - Liver/ct: backbone.swin.* -> backbone.* (strip swin wrapper)
        - Thyroid: backbone.resnet.* -> backbone.* (strip resnet wrapper)
        - Cervical/pap: head.* -> classifier.* (map head to classifier)
        """
        remapped = dict(state_dict)
        
        # HuggingFace Swin (swin.embeddings/encoder/layernorm, q/k/v tách rời) -> timm Swin.
        # Checkpoint này dùng naming của transformers (layernorm_before, attention.self.query...),
        # không phải naming timm (norm1, attn.qkv...), nên phải map cả cây key.
        if any(k.startswith("backbone.swin.encoder.") for k in state_dict):
            hf_qkv_pattern = re.compile(
                r"^backbone\.swin\.encoder\.layers\.(\d+)\.blocks\.(\d+)\."
                r"attention\.self\.(query|key|value)\.(weight|bias)$"
            )
            # HF gắn downsample vào cuối stage N; timm gắn vào đầu stage N+1.
            hf_downsample_pattern = re.compile(r"^backbone\.swin\.encoder\.layers\.(\d+)\.downsample\.(.+)$")
            hf_simple_map = {
                "backbone.swin.embeddings.patch_embeddings.projection.": "backbone.patch_embed.proj.",
                "backbone.swin.embeddings.norm.": "backbone.patch_embed.norm.",
                "backbone.swin.layernorm.": "backbone.norm.",
                "attention.output.dense.": "attn.proj.",
                "attention.self.relative_position_bias_table": "attn.relative_position_bias_table",
                "intermediate.dense.": "mlp.fc1.",
                "output.dense.": "mlp.fc2.",
                "layernorm_before.": "norm1.",
                "layernorm_after.": "norm2.",
            }
            hf_sd: dict[str, torch.Tensor] = {}
            qkv_parts: dict[str, dict[str, torch.Tensor]] = {}
            for key, val in remapped.items():
                match = hf_qkv_pattern.match(key)
                if match:
                    layer, block, part, param = match.groups()
                    target = f"backbone.layers.{layer}.blocks.{block}.attn.qkv.{param}"
                    qkv_parts.setdefault(target, {})[part] = val
                    continue
                match = hf_downsample_pattern.match(key)
                if match:
                    layer, rest = match.groups()
                    hf_sd[f"backbone.layers.{int(layer) + 1}.downsample.{rest}"] = val
                    continue
                if key.endswith("attention.self.relative_position_index"):
                    continue
                new_key = key
                for old, new in hf_simple_map.items():
                    new_key = new_key.replace(old, new)
                new_key = new_key.replace("backbone.swin.encoder.layers.", "backbone.layers.", 1)
                new_key = new_key.replace("backbone.swin.", "backbone.", 1)
                hf_sd[new_key] = val
            for target, parts in qkv_parts.items():
                hf_sd[target] = torch.cat([parts["query"], parts["key"], parts["value"]], dim=0)
            remapped = hf_sd

        # Check if checkpoint has backbone.classifier.weight/bias but model expects classifier.weight/bias
        if "classifier.weight" in model_keys and "backbone.classifier.weight" in state_dict:
            if "classifier.weight" not in state_dict:
                for key in list(remapped.keys()):
                    if key.startswith("backbone.classifier."):
                        new_key = key.replace("backbone.classifier.", "classifier.", 1)
                        if new_key in model_keys:
                            remapped[new_key] = remapped.pop(key)
                            logger.debug("Remapped %s -> %s", key, new_key)
        
        # DenseNet: backbone.classifier.* -> classifier.* (explicit handling for DenseNet classifier)
        if any(k.startswith("backbone.classifier.") for k in state_dict):
            for key in list(remapped.keys()):
                if key.startswith("backbone.classifier."):
                    new_key = key.replace("backbone.classifier.", "classifier.", 1)
                    if new_key in model_keys and new_key not in remapped:
                        remapped[new_key] = remapped.pop(key)
                        logger.debug("Remapped DenseNet classifier: %s -> %s", key, new_key)

        # Liver/ct: backbone.swin.* -> backbone.* (custom swin wrapper)
        if any(k.startswith("backbone.swin.") for k in state_dict):
            for key in list(remapped.keys()):
                if key.startswith("backbone.swin."):
                    new_key = key.replace("backbone.swin.", "backbone.", 1)
                    if new_key in model_keys and new_key not in remapped:
                        remapped[new_key] = remapped.pop(key)
                        logger.debug("Remapped liver/ct: %s -> %s", key, new_key)
        
        # Thyroid: backbone.resnet.* -> backbone.* (custom convnext wrapper)
        if any(k.startswith("backbone.resnet.") for k in state_dict):
            for key in list(remapped.keys()):
                if key.startswith("backbone.resnet."):
                    new_key = key.replace("backbone.resnet.", "backbone.", 1)
                    if new_key in model_keys and new_key not in remapped:
                        remapped[new_key] = remapped.pop(key)
                        logger.debug("Remapped thyroid: %s -> %s", key, new_key)
        
        # Cervical/pap: head.* -> classifier.* (efficientnet-v2 separate head)
        if any(k.startswith("head.") for k in state_dict):
            for key in list(remapped.keys()):
                if key.startswith("head."):
                    new_key = key.replace("head.", "classifier.", 1)
                    if new_key in model_keys and new_key not in remapped:
                        remapped[new_key] = remapped.pop(key)
                        logger.debug("Remapped cervical/pap: %s -> %s", key, new_key)
        
        return remapped


# Global model cache: path -> (wrapper, device)
_model_cache: dict[str, tuple[MedicalCNNClassifierWrapper, str]] = {}


def get_model_cache_info() -> dict[str, str]:
    """Trả về thông tin model đang được cache.

    Returns:
        Dict mapping model path -> device.
    """
    return {path: device for path, (_, device) in _model_cache.items()}


def clear_model_cache() -> None:
    """Xóa toàn bộ model cache. Dùng khi cần giải phóng GPU memory."""
    _model_cache.clear()
    logger.info("Đã xóa toàn bộ model cache")


def load_cnn_classifier(
    path: str | Path, device: str | None = None, *, use_cache: bool = True
) -> MedicalCNNClassifierWrapper:
    """Load CNN classifier với optional caching.

    Args:
        path: Đường dẫn đến model file.
        device: Device để load model (cpu/cuda).
        use_cache: Nếu True, tái sử dụng model đã load từ cùng path.

    Returns:
        MedicalCNNClassifierWrapper instance.
    """
    cache_key = str(Path(path).resolve())
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if use_cache and cache_key in _model_cache:
        cached_wrapper, cached_device = _model_cache[cache_key]
        if cached_device == target_device:
            logger.debug("Sử dụng model cache: %s (@%s)", cache_key, target_device)
            return cached_wrapper
        else:
            logger.info(
                "Model cache device mismatch (%s vs %s), load lại", cached_device, target_device
            )

    logger.info("Đang load CNN classifier từ %s (@%s)", cache_key, target_device)
    wrapper = MedicalCNNClassifierWrapper.load(path, device=target_device)

    if use_cache:
        _model_cache[cache_key] = (wrapper, target_device)
        logger.info("Đã cache model: %s (@%s)", cache_key, target_device)

    return wrapper


def is_cnn_classifier_path(path: str | Path) -> bool:
    source = Path(path)
    if not source.is_file() or source.suffix != ".pt":
        return False
    try:
        # Use weights_only=True for security - only check structure, don't execute pickle
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return isinstance(checkpoint, dict) and {"model_state_dict", "class_labels", "num_classes"}.issubset(checkpoint)


__all__ = ["MedicalCNNClassifier", "MedicalCNNClassifierWrapper", "is_cnn_classifier_path", "load_cnn_classifier"]
