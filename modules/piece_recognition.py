from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PIECES = "KQRBNPkqrbnp"
EMPTY = "."
TEMPLATE_FORMAT_VERSION = 2


class PieceRecognizer:
    """Conservative template matcher. Uncertain squares are returned as None."""

    def __init__(
        self,
        template_path: str | Path,
        minimum_confidence: float = 0.58,
        minimum_margin: float = 0.015,
    ) -> None:
        self.template_path = Path(template_path)
        self.minimum_confidence = minimum_confidence
        self.minimum_margin = minimum_margin
        self.templates: dict[str, list[np.ndarray]] = {}
        self.load_error: str | None = None
        self.load()

    @staticmethod
    def normalize(crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            raise ValueError("Cannot create a template from an empty crop")
        height, width = crop.shape[:2]
        inset_x = max(2, round(width * 0.10))
        inset_y = max(2, round(height * 0.10))
        crop = crop[inset_y:height - inset_y, inset_x:width - inset_x]
        if crop.size == 0:
            raise ValueError("Cannot create a template from an empty crop")
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def load(self) -> None:
        if not self.template_path.is_file():
            return
        with np.load(self.template_path, allow_pickle=False) as data:
            if not {"labels", "images"}.issubset(data.files):
                self.load_error = "template file format is unsupported; run CALIBRATE"
                return
            if (
                "version" not in data.files
                or int(data["version"].item()) != TEMPLATE_FORMAT_VERSION
            ):
                self.load_error = "piece templates are outdated; run CALIBRATE"
                return
            labels = data["labels"].astype(str)
            images = data["images"]
            for label, image in zip(labels, images):
                normalized_label = str(label)
                if normalized_label in (*PIECES, EMPTY):
                    self.templates.setdefault(normalized_label, []).append(image.copy())

    def add_template(self, label: str, crop: np.ndarray) -> None:
        if label not in (*PIECES, EMPTY):
            raise ValueError(f"Invalid template label: {label!r}")
        template = self.normalize(crop)
        samples = self.templates.setdefault(label, [])
        if len(samples) >= 20:
            samples.pop(0)
        samples.append(template)

    def save(self) -> None:
        self.template_path.parent.mkdir(parents=True, exist_ok=True)
        labels: list[str] = []
        images: list[np.ndarray] = []
        for label, samples in self.templates.items():
            labels.extend([label] * len(samples))
            images.extend(samples)
        np.savez_compressed(
            self.template_path,
            version=np.asarray(TEMPLATE_FORMAT_VERSION, dtype=np.int16),
            labels=np.asarray(labels, dtype="<U1"),
            images=np.stack(images) if images else np.empty((0, 48, 48), dtype=np.uint8),
        )
        self.load_error = None

    def clear(self) -> None:
        self.templates.clear()
        if self.template_path.exists():
            self.template_path.unlink()

    def ready(self) -> bool:
        return all(label in self.templates for label in (*PIECES, EMPTY))

    def recognize(
        self,
        crops: dict[tuple[int, int], np.ndarray],
    ) -> tuple[dict[tuple[int, int], str | None], dict[tuple[int, int], float], float]:
        grid: dict[tuple[int, int], str | None] = {}
        scores: dict[tuple[int, int], float] = {}
        for position, crop in crops.items():
            if not self.ready() or crop.size == 0:
                grid[position], scores[position] = None, 0.0
                continue
            candidate = self.normalize(crop)
            class_scores = {
                label: max(
                    1.0
                    - float(
                        cv2.absdiff(candidate, sample).mean()
                        / 255.0
                    )
                    for sample in samples
                )
                for label, samples in self.templates.items()
                if samples
            }
            ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
            if not ranked:
                grid[position], scores[position] = None, 0.0
                continue
            label, best = ranked[0]
            confidence = max(0.0, min(1.0, best))
            second_confidence = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = confidence - second_confidence
            scores[position] = confidence
            grid[position] = (
                label
                if (
                    confidence >= self.minimum_confidence
                    and margin >= self.minimum_margin
                )
                else None
            )
        overall = float(np.mean(list(scores.values()))) if scores else 0.0
        return grid, scores, overall
