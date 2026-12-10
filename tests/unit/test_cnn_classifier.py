from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from medical.classifier import MedicalClassifierModel
from medical.cnn_classifier import MedicalCNNClassifier, is_cnn_classifier_path


class CNNDummyWrapper:
    def __init__(self, model, class_labels, device=None):
        self.model = model
        self.class_labels = class_labels
        self.device = device

    def predict(self, source, *, top_k=3):
        return [
            {"label": self.class_labels[0], "confidence": 0.9, "probabilities": {self.class_labels[0]: 0.9}}
        ]


class CNNClassifierTests(unittest.TestCase):
    def test_model_forward_pass(self) -> None:
        model = MedicalCNNClassifier(num_classes=7, backbone="resnet18", pretrained=False)
        import torch
        x = torch.randn(2, 3, 320, 320)
        out = model(x)
        self.assertEqual(out.shape, (2, 7))

    def test_different_backbones(self) -> None:
        for backbone in ["resnet50", "efficientnet_b0"]:
            model = MedicalCNNClassifier(num_classes=7, backbone=backbone, pretrained=False)
            import torch
            x = torch.randn(1, 3, 320, 320)
            out = model(x)
            self.assertEqual(out.shape, (1, 7))

    def test_invalid_backbone_raises(self) -> None:
        with self.assertRaises(ValueError):
            MedicalCNNClassifier(num_classes=7, backbone="unknown")

    def test_save_and_load_roundtrip(self) -> None:
        model = MedicalCNNClassifier(num_classes=3, backbone="resnet18", pretrained=False)
        class_labels = ("A", "B", "C")
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.pt"
            import torch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_labels": class_labels,
                    "backbone": model.backbone_name,
                    "num_classes": model.num_classes,
                    "dropout": model.dropout,
                    "image_size": 160,
                },
                path,
            )
            self.assertTrue(path.exists())
            from medical.cnn_classifier import MedicalCNNClassifierWrapper
            loaded = MedicalCNNClassifierWrapper.load(path, device="cpu")
            self.assertEqual(loaded.class_labels, class_labels)
            self.assertEqual(loaded.image_size, 160)

    def test_load_defaults_image_size_320_when_missing(self) -> None:
        model = MedicalCNNClassifier(num_classes=2, backbone="resnet18", pretrained=False)
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "legacy.pt"
            import torch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_labels": ("A", "B"),
                    "backbone": model.backbone_name,
                    "num_classes": 2,
                },
                path,
            )
            from medical.cnn_classifier import MedicalCNNClassifierWrapper
            loaded = MedicalCNNClassifierWrapper.load(path, device="cpu")
            self.assertEqual(loaded.image_size, 320)

    def test_predict_uses_checkpoint_image_size(self) -> None:
        from unittest.mock import patch

        import torch

        from medical.cnn_classifier import MedicalCNNClassifierWrapper

        model = MedicalCNNClassifier(num_classes=2, backbone="resnet18", pretrained=False)
        wrapper = MedicalCNNClassifierWrapper(model, ("A", "B"), device="cpu", image_size=96)
        with patch("medical.cnn_classifier._load_image_as_tensor", return_value=torch.zeros(3, 96, 96)) as load_mock:
            wrapper.predict(Path("scan.png"), top_k=1)
        self.assertEqual(load_mock.call_args.kwargs["image_size"], 96)

    def test_allow_list_blocks_unknown_target(self) -> None:
        """Test that loading a model for a target not in allow-list is blocked."""
        import tempfile
        from pathlib import Path

        import torch

        from medical.cnn_classifier import MedicalCNNClassifierWrapper
        
        # Create a model for a target NOT in allow-list (e.g., "nonexistent_cancer")
        model = MedicalCNNClassifier(num_classes=2, backbone="resnet18", pretrained=False)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nonexistent_model.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_labels": ("normal", "nodule"),
                "backbone": "resnet18",
                "num_classes": 2,
                "target": "nonexistent_cancer",  # Not in allow-list
            }, path)
            
            # Should be blocked by allow-list check
            with self.assertRaises(RuntimeError) as cm:
                MedicalCNNClassifierWrapper.load(path, device="cpu")
            self.assertIn("not in allow-list", str(cm.exception))

    def test_allow_list_blocks_key_mismatch_when_target_allowed(self) -> None:
        """Test that key mismatch is still caught even when target is in allow-list."""
        import tempfile
        from pathlib import Path

        import torch

        from medical.cnn_classifier import MedicalCNNClassifierWrapper
        
        # Create a model for "brain" (which IS in allow-list) but with mismatched keys
        model = MedicalCNNClassifier(num_classes=3, backbone="resnet18", pretrained=False)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "brain_bad_keys.pt"
            # Corrupt the state dict by adding extra keys that don't exist in the model
            state_dict = model.state_dict()
            bad_state_dict = dict(state_dict)
            bad_state_dict["extra_fake_key.weight"] = torch.randn(10, 10)
            bad_state_dict["another_fake_key.bias"] = torch.randn(10)
            torch.save({
                "model_state_dict": bad_state_dict,
                "class_labels": ("glioma", "meningioma", "pituitary"),
                "backbone": "resnet18",
                "num_classes": 3,
                "target": "brain",  # IS in allow-list
            }, path)
            
            # Should be blocked by key mismatch check even though target is allowed
            with self.assertRaises(RuntimeError) as cm:
                MedicalCNNClassifierWrapper.load(path, device="cpu")
            self.assertIn("Key mismatch after remap", str(cm.exception))

    def test_linear_head_detected_with_backbone_prefix(self) -> None:
        """classifier.weight/bias ở cấp cao nhất là head tuyến tính, dù có backbone. prefix."""
        from medical.cnn_classifier import MedicalCNNClassifierWrapper

        keys = ["backbone.features.0.0.weight", "classifier.weight", "classifier.bias"]
        _, head = MedicalCNNClassifierWrapper._detect_backbone_and_head(keys, 3, "efficientnet_b0", "mlp")
        self.assertEqual(head, "linear")

    def test_huggingface_swin_remap_to_timm(self) -> None:
        """Checkpoint HF Swin (q/k/v tách, downsample lệch stage) phải map đúng sang timm Swin."""
        import torch

        from medical.cnn_classifier import MedicalCNNClassifierWrapper

        hf_sd = {
            "backbone.swin.embeddings.norm.weight": torch.zeros(4),
            "backbone.swin.encoder.layers.0.blocks.0.layernorm_before.weight": torch.zeros(4),
            "backbone.swin.encoder.layers.0.blocks.0.attention.self.query.weight": torch.ones(2, 4),
            "backbone.swin.encoder.layers.0.blocks.0.attention.self.key.weight": torch.full((2, 4), 2.0),
            "backbone.swin.encoder.layers.0.blocks.0.attention.self.value.weight": torch.full((2, 4), 3.0),
            "backbone.swin.encoder.layers.0.blocks.0.attention.self.relative_position_index": torch.zeros(1, 1),
            "backbone.swin.encoder.layers.0.downsample.norm.weight": torch.zeros(4),
        }
        model_keys = {
            "backbone.patch_embed.norm.weight",
            "backbone.layers.0.blocks.0.norm1.weight",
            "backbone.layers.0.blocks.0.attn.qkv.weight",
            "backbone.layers.1.downsample.norm.weight",
        }
        out = MedicalCNNClassifierWrapper._remap_state_dict_for_model(hf_sd, model_keys, "linear")
        self.assertEqual(set(out), model_keys)
        qkv = out["backbone.layers.0.blocks.0.attn.qkv.weight"]
        self.assertEqual(tuple(qkv.shape), (6, 4))
        self.assertTrue(torch.equal(qkv[0:2], torch.ones(2, 4)))
        self.assertTrue(torch.equal(qkv[2:4], torch.full((2, 4), 2.0)))
        self.assertTrue(torch.equal(qkv[4:6], torch.full((2, 4), 3.0)))

    def test_detect_cnn_checkpoint(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cnn_model.pt"
            import torch
            torch.save({"model_state_dict": {}, "class_labels": ("A",), "backbone": "resnet50", "num_classes": 1}, path)
            self.assertTrue(is_cnn_classifier_path(path))

    def test_centroid_model_not_detected_as_cnn(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "centroid.pt"
            dummy = MedicalClassifierModel(class_labels=("A",), centroids=np.zeros((1, 3072), dtype=np.float32))
            import pickle
            with open(path, "wb") as f:
                pickle.dump(dummy, f)
            self.assertFalse(is_cnn_classifier_path(path))
