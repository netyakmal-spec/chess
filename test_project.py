from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import chess
import cv2
import numpy as np
import tempfile
from subprocess import CompletedProcess
from unittest.mock import MagicMock, patch

from main import (
    Dashboard,
    make_calibration_preview,
    select_initial_connection,
    square_center,
)
from modules.board_detector import BoardDetection, BoardDetector
from modules.fen_builder import grid_to_fen, validate_fen
from modules.piece_recognition import PieceRecognizer
from modules.screen import DeviceStatus, ScreenCapture
from modules.verification import find_opponent_reply


def test_starting_fen_is_valid():
    rows = (
        "rnbqkbnr",
        "pppppppp",
        "........",
        "........",
        "........",
        "........",
        "PPPPPPPP",
        "RNBQKBNR",
    )
    grid: dict[tuple[int, int], str | None] = {
        (r, c): piece for r, line in enumerate(rows) for c, piece in enumerate(line)
    }
    valid, result = validate_fen(grid_to_fen(grid))
    assert valid
    assert isinstance(result, chess.Board)
    assert result.board_fen() == chess.Board().board_fen()


def test_uncertain_squares_are_not_encoded_as_empty():
    grid: dict[tuple[int, int], str | None] = {
        (r, c): "." for r in range(8) for c in range(8)
    }
    grid[(0, 0)] = None
    try:
        grid_to_fen(grid)
    except ValueError as exc:
        assert "Uncertain square" in str(exc)
    else:
        raise AssertionError("uncertain square was silently treated as empty")


def test_opponent_reply_must_be_one_legal_move():
    current = chess.Board()
    current.push_uci("e2e4")
    reply = current.copy()
    reply.push_uci("e7e5")
    assert find_opponent_reply(current, reply) is not None
    impossible = current.copy()
    impossible.push_uci("e7e5")
    impossible.push_uci("d2d4")
    assert find_opponent_reply(current, impossible) is None


def test_screen_coordinates_and_flipped_coordinates():
    detection = BoardDetection(100, 200, 800, 800, 1.0, "manual")
    assert square_center(chess.E2, detection) == (550, 850)
    assert square_center(chess.E2, detection, flipped=True) == (450, 350)


def test_recognizer_without_templates_returns_uncertain():
    recognizer = PieceRecognizer("unused.npz")
    grid, confidence, overall = recognizer.recognize({(0, 0): np.zeros((10, 10, 3), dtype=np.uint8)})
    assert grid[(0, 0)] is None
    assert confidence[(0, 0)] == 0
    assert overall == 0


def test_template_archive_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/templates.npz"
        recognizer = PieceRecognizer(path)
        crop = np.full((24, 24, 3), 127, dtype=np.uint8)
        for label in "KQRBNPkqrbnp.":
            recognizer.add_template(label, crop)
        recognizer.save()
        restored = PieceRecognizer(path)
        assert restored.ready()
        assert all(len(restored.templates[label]) == 1 for label in "KQRBNPkqrbnp.")
        assert restored.load_error is None


def test_legacy_template_file_requires_recalibration():
    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/legacy.npz"
        np.savez_compressed(
            path,
            labels=np.asarray(["."], dtype="<U1"),
            images=np.zeros((1, 48, 48), dtype=np.uint8),
        )
        recognizer = PieceRecognizer(path)
        assert not recognizer.ready()
        assert recognizer.load_error == "piece templates are outdated; run CALIBRATE"


def test_manual_board_calibration_centers_near_square_selection():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        detector.save_manual((10, 20, 200, 180))
        detection = detector.load_manual(np.zeros((500, 500, 3), dtype=np.uint8))
        assert detection is not None
        assert detection.box == (20, 20, 180, 180)


def test_auto_chessboard_detection_takes_priority_over_saved_manual_box():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        detector.save_manual((20, 20, 180, 180))
        frame = np.full((500, 500, 3), 80, dtype=np.uint8)
        origin, cell_size = 100, 38
        for row in range(8):
            for col in range(8):
                shade = 230 if (row + col) % 2 else 50
                x1 = origin + col * cell_size
                y1 = origin + row * cell_size
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x1 + cell_size, y1 + cell_size),
                    (shade, shade, shade),
                    thickness=-1,
                )
        detection = detector.detect(frame)
        assert detection is not None
        assert detection.method == "chessboard"
        assert abs(detection.x - origin) <= 2
        assert abs(detection.y - origin) <= 2


def test_auto_color_grid_detection_requires_a_complete_checkerboard():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        frame = np.full((1600, 720, 3), 30, dtype=np.uint8)
        origin_y, cell_size = 496, 90
        colors = ((120, 150, 90), (235, 235, 210))
        for row in range(8):
            for col in range(8):
                shade = colors[(row + col) % 2]
                cv2.rectangle(
                    frame,
                    (col * cell_size, origin_y + row * cell_size),
                    ((col + 1) * cell_size - 1, origin_y + (row + 1) * cell_size - 1),
                    shade,
                    thickness=-1,
                )
        with patch(
            "modules.board_detector.cv2.findChessboardCorners",
            return_value=(False, None),
        ):
            with patch("modules.board_detector.cv2.findContours", return_value=([], None)):
                detection = detector.detect_automatic(frame)
        assert detection is not None
        assert detection.method == "checkerboard"
        assert detection.box == (0, 496, 720, 720)


def test_auto_color_grid_detection_rejects_partial_checkerboard_candidates():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        frame = np.full((1600, 720, 3), 30, dtype=np.uint8)
        cell_size = 90
        colors = ((120, 150, 90), (235, 235, 210))
        for row in range(4):
            for col in range(8):
                shade = colors[(row + col) % 2]
                cv2.rectangle(
                    frame,
                    (col * cell_size, 496 + row * cell_size),
                    ((col + 1) * cell_size - 1, 496 + (row + 1) * cell_size - 1),
                    shade,
                    thickness=-1,
                )
        with patch(
            "modules.board_detector.cv2.findChessboardCorners",
            return_value=(False, None),
        ):
            with patch("modules.board_detector.cv2.findContours", return_value=([], None)):
                assert detector.detect_automatic(frame) is None


def test_auto_detection_cache_is_reused_and_cleared_on_request():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        frame = np.full((500, 500, 3), 30, dtype=np.uint8)
        origin, cell_size = 50, 50
        colors = ((120, 150, 90), (235, 235, 210))
        for row in range(8):
            for col in range(8):
                shade = colors[(row + col) % 2]
                cv2.rectangle(
                    frame,
                    (origin + col * cell_size, origin + row * cell_size),
                    (origin + (col + 1) * cell_size - 1, origin + (row + 1) * cell_size - 1),
                    shade,
                    thickness=-1,
                )
        with patch(
            "modules.board_detector.cv2.findChessboardCorners",
            return_value=(False, None),
        ):
            with patch("modules.board_detector.cv2.findContours", return_value=([], None)):
                with patch.object(
                    detector,
                    "_detect_checkerboard_colors",
                    wraps=detector._detect_checkerboard_colors,
                ) as scan_grid:
                    first = detector.detect_automatic(frame)
                    second = detector.detect_automatic(frame)
                    assert first == second
                    assert scan_grid.call_count == 1
                    detector.clear_automatic_cache()
                    detector.detect_automatic(frame)
                    assert scan_grid.call_count == 2


def test_saved_manual_board_is_fallback_when_auto_detection_fails():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        detector.save_manual((100, 120, 200, 200))
        detection = detector.detect(np.zeros((500, 500, 3), dtype=np.uint8))
        assert detection is not None
        assert detection.method == "manual"
        assert detection.box == (100, 120, 200, 200)


def test_auto_calibration_detection_does_not_use_manual_fallback():
    with tempfile.TemporaryDirectory() as directory:
        detector = BoardDetector(f"{directory}/board.json")
        detector.save_manual((100, 120, 200, 200))
        blank_frame = np.zeros((500, 500, 3), dtype=np.uint8)
        with patch(
            "modules.board_detector.cv2.findChessboardCorners",
            return_value=(False, None),
        ) as find_corners:
            with patch("modules.board_detector.cv2.findContours", return_value=([], None)):
                assert detector.detect_automatic(blank_frame) is None
                detection = detector.detect(blank_frame)
                assert find_corners.call_count == 1
        assert detection is not None
        assert detection.method == "manual"


def test_screen_capture_retries_empty_png():
    expected = np.full((8, 8, 3), 91, dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".png", expected)
    assert encoded_ok
    results = iter(
        (
            CompletedProcess([], 0, b"", b""),
            CompletedProcess([], 0, encoded.tobytes(), b""),
        )
    )
    capture = ScreenCapture(adb_path="adb", serial="test-device")
    with patch("modules.screen.subprocess.run", side_effect=list(results)):
        with patch("modules.screen.time.sleep"):
            actual = capture.capture()
    assert np.array_equal(actual, expected)


def test_wireless_endpoint_validation():
    assert ScreenCapture.validate_endpoint("192.168.1.25:43210") == "192.168.1.25:43210"
    assert ScreenCapture.validate_endpoint("[fe80::1]:5555") == "[fe80::1]:5555"
    for endpoint in ("host.local:5555", "192.168.1.2", "192.168.1.2:0", "192.168.1.2:65536"):
        try:
            ScreenCapture.validate_endpoint(endpoint)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid endpoint accepted: {endpoint}")


def test_wireless_pairing_saves_only_connection_endpoint():
    with tempfile.TemporaryDirectory() as directory:
        saved_path = f"{directory}/wireless_device.txt"
        capture = ScreenCapture(
            adb_path="adb",
            wireless_device_file=saved_path,
        )
        responses = [
            CompletedProcess(
                ["adb", "pair"],
                0,
                stdout="Successfully paired",
                stderr="",
            ),
            CompletedProcess(
                ["adb", "connect"],
                0,
                stdout="connected to 192.168.1.25:5555",
                stderr="",
            ),
            CompletedProcess(
                ["adb", "devices"],
                0,
                stdout="List of devices attached\n192.168.1.25:5555 device\n",
                stderr="",
            ),
        ]
        with patch("modules.screen.subprocess.run", side_effect=responses) as run:
            status = capture.pair_wireless(
                "192.168.1.25:43210",
                "123456",
                "192.168.1.25:5555",
            )
        assert status.connected
        assert status.serial == "192.168.1.25:5555"
        assert run.call_args_list[0].kwargs["input"] == "123456\n"
        assert Path(saved_path).read_text(encoding="utf-8") == "192.168.1.25:5555"
        assert capture.saved_wireless_endpoint() == "192.168.1.25:5555"


def test_initial_connection_menu_selects_usb():
    screen = MagicMock()
    expected = DeviceStatus(True, "usb-serial", "connected")
    screen.status.return_value = expected
    with patch("builtins.input", return_value="2"):
        status, wireless = select_initial_connection(screen)
    assert status == expected
    assert not wireless
    screen.status.assert_called_once()


def test_initial_connection_menu_selects_wireless_pairing():
    screen = MagicMock()
    screen.saved_wireless_endpoint.return_value = None
    expected = DeviceStatus(True, "192.168.1.25:5555", "wireless connected")
    screen.pair_wireless.return_value = expected
    inputs = ["1", "P", "192.168.1.25:43210", "192.168.1.25:5555"]
    with patch("builtins.input", side_effect=inputs):
        with patch("main.getpass.getpass", return_value="123456"):
            status, wireless = select_initial_connection(screen)
    assert status == expected
    assert wireless
    screen.pair_wireless.assert_called_once_with(
        "192.168.1.25:43210",
        "123456",
        "192.168.1.25:5555",
    )


def test_dashboard_does_not_repeat_unchanged_terminal_output():
    dashboard = Dashboard()
    output = StringIO()
    with redirect_stdout(output):
        dashboard.show()
        initial = output.getvalue()
        output.seek(0)
        output.truncate(0)
        dashboard.show()
        unchanged = output.getvalue()
        dashboard.values["Current turn"] = "White"
        dashboard.show()
        changed = output.getvalue()
    assert "ROBLOX CHESS AI" in initial
    assert unchanged == ""
    assert "\x1b[s" in changed
    assert "\x1b[2J" not in changed


def test_calibration_preview_is_rescaled_for_large_screenshot():
    frame = np.zeros((1612, 720, 3), dtype=np.uint8)
    preview, scale = make_calibration_preview(frame, max_width=360)
    assert preview.shape == (806, 360, 3)
    assert scale == 0.5


def test_flat_matching_templates_remain_uncertain():
    recognizer = PieceRecognizer("unused.npz")
    crop = np.full((48, 48, 3), 127, dtype=np.uint8)
    template = recognizer.normalize(crop)
    recognizer.templates = {
        label: [template]
        for label in "KQRBNPkqrbnp."
    }
    grid, scores, _ = recognizer.recognize({(0, 0): crop})
    assert grid[(0, 0)] is None
    assert scores[(0, 0)] == 1.0



