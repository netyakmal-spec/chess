from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BoardDetection:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    method: str

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


class BoardDetector:
    def __init__(self, calibration_path: str | Path, minimum_side: int = 160) -> None:
        self.calibration_path = Path(calibration_path)
        self.minimum_side = minimum_side
        self._automatic_cache: tuple[tuple[int, int], BoardDetection] | None = None
        self._automatic_failure_cache: tuple[tuple[int, int], float] | None = None

    def clear_automatic_cache(self) -> None:
        self._automatic_cache = None
        self._automatic_failure_cache = None

    def _remember_automatic(
        self,
        frame: np.ndarray,
        detection: BoardDetection,
    ) -> BoardDetection:
        self._automatic_cache = (frame.shape[:2], detection)
        self._automatic_failure_cache = None
        return detection

    def save_manual(self, box: tuple[int, int, int, int]) -> None:
        x, y, width, height = box
        if width < self.minimum_side or height < self.minimum_side:
            raise ValueError(f"Board selection must be at least {self.minimum_side}px per side")
        if abs(width - height) / max(width, height) > 0.12:
            raise ValueError("Selected board must be approximately square")
        side = min(width, height)
        x += (width - side) // 2
        y += (height - side) // 2
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        self.calibration_path.write_text(
            json.dumps({"x": x, "y": y, "width": side, "height": side}, indent=2),
            encoding="utf-8",
        )

    def load_manual(self, frame: np.ndarray) -> BoardDetection | None:
        if not self.calibration_path.is_file():
            return None
        try:
            data = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            x, y = int(data["x"]), int(data["y"])
            width, height = int(data["width"]), int(data["height"])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None
        frame_height, frame_width = frame.shape[:2]
        if (
            width < self.minimum_side
            or height < self.minimum_side
            or x < 0
            or y < 0
            or x + width > frame_width
            or y + height > frame_height
            or abs(width - height) / max(width, height) > 0.12
        ):
            return None
        side = min(width, height)
        return BoardDetection(x, y, side, side, 1.0, "manual")

    def detect(self, frame: np.ndarray) -> BoardDetection | None:
        automatic = self.detect_automatic(frame)
        if automatic is not None:
            return automatic
        return self.load_manual(frame)

    def detect_automatic(self, frame: np.ndarray) -> BoardDetection | None:
        height, width = frame.shape[:2]
        if self._automatic_cache is not None:
            cached_shape, cached_detection = self._automatic_cache
            if cached_shape == (height, width):
                return cached_detection
            self.clear_automatic_cache()
        if self._automatic_failure_cache is not None:
            cached_shape, last_attempt = self._automatic_failure_cache
            if cached_shape == (height, width) and time.monotonic() - last_attempt < 3.0:
                return None
            self._automatic_failure_cache = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, 900.0 / max(height, width))
        if scale < 1.0:
            detection_gray = cv2.resize(
                gray,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            detection_gray = gray

        checkerboard = self._detect_checkerboard_colors(detection_gray, scale, width, height)
        if checkerboard is not None:
            return self._remember_automatic(frame, checkerboard)

        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        found, corners = cv2.findChessboardCorners(
            detection_gray,
            (7, 7),
            flags=flags,
        )
        if found and corners is not None:
            points = corners.reshape(7, 7, 2).astype(np.float32) / scale
            cell_width = float(np.median(np.linalg.norm(np.diff(points, axis=1), axis=2)))
            cell_height = float(np.median(np.linalg.norm(np.diff(points, axis=0), axis=2)))
            board_width = round(cell_width * 8)
            board_height = round(cell_height * 8)
            x = round(float(points[:, :, 0].min()) - cell_width)
            y = round(float(points[:, :, 1].min()) - cell_height)
            if (
                min(board_width, board_height) >= self.minimum_side
                and abs(board_width - board_height) / max(board_width, board_height) <= 0.12
                and x >= 0
                and y >= 0
                and x + board_width <= width
                and y + board_height <= height
            ):
                side = min(board_width, board_height)
                return self._remember_automatic(
                    frame,
                    BoardDetection(x, y, side, side, 0.95, "chessboard"),
                )

        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 130)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, int, int, int, int]] = []
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            side = min(box_width, box_height)
            if side < self.minimum_side:
                continue
            ratio = box_width / max(box_height, 1)
            area_ratio = box_width * box_height / (width * height)
            if 0.88 <= ratio <= 1.12 and 0.04 <= area_ratio <= 0.9:
                square_score = 1.0 - abs(1.0 - ratio)
                size_score = min(area_ratio / 0.2, 1.0)
                candidates.append((square_score * size_score, x, y, box_width, box_height))
        if candidates:
            score, x, y, box_width, box_height = max(
                candidates,
                key=lambda item: (item[0], min(item[3], item[4])),
            )
            side = min(box_width, box_height)
            x += (box_width - side) // 2
            y += (box_height - side) // 2
            return self._remember_automatic(
                frame,
                BoardDetection(x, y, side, side, float(score), "contour"),
            )

        self._automatic_failure_cache = ((height, width), time.monotonic())
        return None

    def _detect_checkerboard_colors(
        self,
        gray: np.ndarray,
        scale: float,
        frame_width: int,
        frame_height: int,
    ) -> BoardDetection | None:
        image_height, image_width = gray.shape
        max_side = min(image_width, image_height)
        minimum_side = max(1, round(self.minimum_side * scale))
        if max_side < minimum_side:
            return None

        side_step = max(2, round(max_side * 0.02))
        smallest_side = max(minimum_side, round(max_side * 0.8))
        sides = list(range(max_side, smallest_side - 1, -side_step))
        if not sides or sides[-1] != smallest_side:
            sides.append(smallest_side)

        integral = cv2.integral(gray, sdepth=cv2.CV_64F)
        row_indices, col_indices = np.indices((8, 8))
        best_score = 20.0
        best_boxes: list[tuple[float, int, int, int]] = []

        for side in sides:
            cell_size = side / 8
            patch_size = max(1, round(cell_size * 0.06))
            patch_area = patch_size * patch_size
            cross_offset = (image_width - side) // 2 if image_height >= image_width else 0
            along_limit = (image_height if image_height >= image_width else image_width) - side
            starts = np.arange(along_limit + 1, dtype=np.float64)[:, None, None]
            portrait = image_height >= image_width
            x_base = cross_offset if portrait else starts
            y_base = starts if portrait else cross_offset
            samples = []
            for row_offset in (0.12, 0.88):
                for col_offset in (0.12, 0.88):
                    x1 = np.rint(
                        x_base + (col_indices + col_offset) * cell_size - patch_size / 2
                    ).astype(int)
                    y1 = np.rint(
                        y_base + (row_indices + row_offset) * cell_size - patch_size / 2
                    ).astype(int)
                    x1 = np.clip(x1, 0, image_width - patch_size)
                    y1 = np.clip(y1, 0, image_height - patch_size)
                    x2 = x1 + patch_size
                    y2 = y1 + patch_size
                    sums = (
                        integral[y2, x2]
                        - integral[y1, x2]
                        - integral[y2, x1]
                        + integral[y1, x1]
                    )
                    samples.append(sums / patch_area)

            tiles = np.median(np.stack(samples), axis=0)
            row_contrast = np.abs(
                np.median(tiles[:, :, ::2], axis=2)
                - np.median(tiles[:, :, 1::2], axis=2)
            )
            col_contrast = np.abs(
                np.median(tiles[:, ::2, :], axis=1)
                - np.median(tiles[:, 1::2, :], axis=1)
            )
            scores = (
                row_contrast.mean(axis=1)
                + col_contrast.mean(axis=1)
                - 0.5 * (row_contrast.std(axis=1) + col_contrast.std(axis=1))
            ) / 2
            valid = (row_contrast.min(axis=1) >= 20) & (col_contrast.min(axis=1) >= 20)
            valid_scores = scores[valid]
            if not valid_scores.size:
                continue
            best_score = max(best_score, float(valid_scores.max()))
            best_boxes = [box for box in best_boxes if box[0] >= best_score - 1.0]
            for along_offset in np.flatnonzero(valid & (scores >= best_score - 1.0)):
                x = cross_offset if portrait else int(along_offset)
                y = int(along_offset) if portrait else cross_offset
                best_boxes.append((float(scores[along_offset]), x, y, side))
            if side == max_side and float(valid_scores.max()) >= 65:
                break

        if not best_boxes:
            return None
        largest_side = max(box[3] for box in best_boxes)
        largest_boxes = sorted(
            (box for box in best_boxes if box[3] == largest_side),
            key=lambda box: box[2],
        )
        y_clusters: list[list[tuple[float, int, int, int]]] = []
        for box in largest_boxes:
            if not y_clusters or box[2] - y_clusters[-1][-1][2] > 2:
                y_clusters.append([box])
            else:
                y_clusters[-1].append(box)
        cluster = max(y_clusters, key=lambda group: len(group))
        _, x, _, side = cluster[0]
        y = round((cluster[0][2] + cluster[-1][2]) / 2)
        original_x = round(x / scale)
        original_y = round(y / scale)
        original_side = round(side / scale)
        if (
            original_x + original_side > frame_width
            or original_y + original_side > frame_height
        ):
            return None
        return BoardDetection(
            original_x,
            original_y,
            original_side,
            original_side,
            min(0.99, best_score / 100),
            "checkerboard",
        )

    @staticmethod
    def square_crops(frame: np.ndarray, detection: BoardDetection) -> dict[tuple[int, int], np.ndarray]:
        crops: dict[tuple[int, int], np.ndarray] = {}
        cell_width = detection.width / 8
        cell_height = detection.height / 8
        for row in range(8):
            for col in range(8):
                x1 = round(detection.x + col * cell_width)
                y1 = round(detection.y + row * cell_height)
                x2 = round(detection.x + (col + 1) * cell_width)
                y2 = round(detection.y + (row + 1) * cell_height)
                crops[(row, col)] = frame[y1:y2, x1:x2]
        return crops
