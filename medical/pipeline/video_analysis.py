from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np

from medical.dataset import sample_medical_video_frames
from medical.pipeline.dataclasses import (
    DetectionFinding,
    MedicalImageAnalyzerConfig,
    PipelineStageResult,
)
from medical.pipeline.detection import _coerce_detections
from medical.validator import ValidationResult


class VideoAnalysisHost(Protocol):
    config: MedicalImageAnalyzerConfig

    def _prepare_image_for_analysis(self, image: np.ndarray, *, modality: str | None) -> np.ndarray: ...

    def _evaluate_image_quality(self, image: np.ndarray, *, modality: str | None = None) -> list[str]: ...

    def _run_pipeline_stages(
        self,
        image: np.ndarray,
        normalized_path: Path,
        validation: ValidationResult,
        *,
        modality_profile: dict[str, Any] | None = None,
        detect_image: np.ndarray | None = None,
    ) -> dict[str, PipelineStageResult]: ...


class VideoAnalysisMixin:
    @staticmethod
    def _fit_video_frame(frame: np.ndarray, image_size: int) -> np.ndarray:
        height, width = frame.shape[:2]
        scale = min(image_size / max(width, 1), image_size / max(height, 1))
        resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        canvas: np.ndarray = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        x = (image_size - resized.shape[1]) // 2
        y = (image_size - resized.shape[0]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        return canvas

    @staticmethod
    def _aggregate_video_detections(items: list[DetectionFinding]) -> list[DetectionFinding]:
        grouped: dict[str, list[DetectionFinding]] = {}
        for item in items:
            grouped.setdefault(item.label, []).append(item)
        aggregated: list[DetectionFinding] = []
        for label_items in grouped.values():
            best = max(label_items, key=lambda item: item.confidence)
            aggregated.append(
                replace(
                    best,
                    confidence=float(np.mean([item.confidence for item in label_items])),
                )
            )
        return sorted(aggregated, key=lambda item: item.confidence, reverse=True)

    def _run_video_samples(
        self,
        source: Path,
        normalized_path: Path,
        validation: ValidationResult,
        modality_profile: dict[str, Any],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        list[DetectionFinding],
        list[DetectionFinding],
        dict[str, PipelineStageResult],
        list[str],
        int,
        int,
    ]:
        host = cast(VideoAnalysisHost, self)
        samples = sample_medical_video_frames(source, max_frames=host.config.video_sample_frames)
        analyzed: list[tuple[int, np.ndarray, np.ndarray, list[DetectionFinding], dict[str, PipelineStageResult]]] = []
        warnings = list(validation.quality_warnings)
        for frame_index, timestamp, frame in samples:
            image = self._fit_video_frame(frame, host.config.image_size)
            prepared = host._prepare_image_for_analysis(image, modality=validation.modality)
            warnings.extend(host._evaluate_image_quality(prepared, modality=validation.modality))
            stages = host._run_pipeline_stages(
                prepared,
                normalized_path,
                validation,
                modality_profile=modality_profile,
                detect_image=image,
            )
            raw = (stages["detect"].details or {}).get("detections", [])
            detections = [
                replace(item, frame_index=frame_index, timestamp_seconds=timestamp)
                for item in _coerce_detections(raw)
            ]
            analyzed.append((frame_index, image, prepared, detections, stages))
        representative = max(
            analyzed,
            key=lambda item: max((finding.confidence for finding in item[3]), default=-1.0),
        )
        representative_index, image, prepared, overlay_detections, stages = representative
        detections = self._aggregate_video_detections(
            [finding for _index, _image, _prepared, findings, _stages in analyzed for finding in findings]
        )
        detect_confidence = float(np.mean([item.confidence for item in detections])) if detections else 0.0
        stages["detect"] = replace(
            stages["detect"],
            status="success" if detections else "uncertain",
            confidence=detect_confidence,
            message=f"Đã tổng hợp dự đoán từ {len(samples)} khung hình trải đều video.",
            details={
                "detections": [
                    {
                        "label": item.label,
                        "confidence": item.confidence,
                        "bbox": list(item.bbox) if item.bbox else None,
                        "segmentation": [list(point) for point in item.segmentation] if item.segmentation else None,
                        "frame_index": item.frame_index,
                        "timestamp_seconds": item.timestamp_seconds,
                    }
                    for item in detections
                ]
            },
        )
        certainty_threshold = modality_profile.get("certainty_threshold")
        if not isinstance(certainty_threshold, (int, float)):
            certainty_threshold = host.config.certainty_threshold
        stages["classify"] = replace(
            stages["classify"],
            status="success" if detect_confidence >= certainty_threshold else "uncertain",
            confidence=detect_confidence,
            message="Đã tính điểm tổng hợp trên các khung video được lấy mẫu.",
            details={"average_confidence": detect_confidence, "certainty_threshold": certainty_threshold},
        )
        stages["report"] = replace(
            stages["report"],
            confidence=min(stages["validate"].confidence, stages["preprocess"].confidence, detect_confidence),
        )
        warnings.append(f"Video được lấy mẫu {len(samples)} khung hình trải đều; overlay dùng khung {representative_index}.")
        if not cv2.imwrite(str(normalized_path), image):
            raise OSError(f"Không thể ghi khung video đại diện: {normalized_path}")
        return (
            image,
            prepared,
            detections,
            overlay_detections,
            stages,
            sorted(set(warnings)),
            len(samples),
            representative_index,
        )