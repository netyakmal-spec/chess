from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import cv2
import getpass

import config
from modules.board_detector import BoardDetection, BoardDetector
from modules.chess_engine import ChessEngine
from modules.fen_builder import grid_to_fen, validate_fen
from modules.move_controller import MoveController
from modules.piece_recognition import PieceRecognizer
from modules.screen import DeviceStatus, ScreenCapture
from modules.verification import find_opponent_reply, same_position


STARTING_LAYOUT = (
    "rnbqkbnr",
    "pppppppp",
    "........",
    "........",
    "........",
    "........",
    "PPPPPPPP",
    "RNBQKBNR",
)


def find_stockfish() -> Path | None:
    for path in config.STOCKFISH_PATHS:
        if path.is_file():
            return path
    return None


def square_center(
    square: chess.Square,
    detection: BoardDetection,
    flipped: bool = False,
) -> tuple[int, int]:
    file_index = chess.square_file(square)
    row = 7 - chess.square_rank(square)
    col = file_index
    if flipped:
        row, col = 7 - row, 7 - col
    return (
        round(detection.x + (col + 0.5) * detection.width / 8),
        round(detection.y + (row + 0.5) * detection.height / 8),
    )


def make_calibration_preview(
    frame,
    max_width: int = config.CALIBRATION_PREVIEW_WIDTH,
) -> tuple:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame, 1.0
    scale = max_width / width
    preview = cv2.resize(
        frame,
        (max_width, round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return preview, scale


def observed_board(
    recognizer: PieceRecognizer,
    detector: BoardDetector,
    frame,
    detection: BoardDetection,
    turn: chess.Color,
) -> tuple[chess.Board | None, str, float]:
    grid, _, overall = recognizer.recognize(detector.square_crops(frame, detection))
    uncertain = [pos for pos, piece in grid.items() if piece is None]
    if uncertain:
        return None, f"uncertain squares: {len(uncertain)}", overall
    try:
        fen = grid_to_fen(grid, turn)
    except ValueError as exc:
        return None, str(exc), overall
    valid, result = validate_fen(fen)
    if not valid or isinstance(result, str):
        return None, f"invalid position: {result}", overall
    return result, fen, overall


def prompt_wireless_connection(screen: ScreenCapture) -> DeviceStatus:
    try:
        mode = input("Wireless mode: [C]onnect already paired / [P]air new device? ").strip().upper()
        if mode == "C":
            endpoint = input("Device IP:port: ").strip()
            return screen.connect_wireless(endpoint)
        if mode != "P":
            return DeviceStatus(False, None, "wireless connection cancelled")

        pairing_endpoint = input("Pairing IP:port (Android Wireless debugging): ").strip()
        pairing_code = getpass.getpass("6-digit pairing code (hidden): ").strip()
        connect_endpoint = input("Device IP:port (Wireless debugging screen): ").strip()
        return screen.pair_wireless(pairing_endpoint, pairing_code, connect_endpoint)
    except (EOFError, OSError, ValueError) as exc:
        return DeviceStatus(False, None, f"wireless setup failed: {exc}")


def select_initial_connection(
    screen: ScreenCapture,
    selection: str | None = None,
) -> tuple[DeviceStatus, bool]:
    if selection is None:
        print("Pilih mode koneksi ADB:")
        print("1. Wireless debugging")
        print("2. USB debugging")
        try:
            selection = input("Pilihan [1/2]: ").strip()
        except EOFError:
            return DeviceStatus(False, None, "connection selection cancelled"), False

    if selection == "1":
        saved_endpoint = screen.saved_wireless_endpoint()
        if saved_endpoint:
            status = screen.connect_wireless(saved_endpoint)
            if status.connected:
                return status, True
            print(f"Saved wireless connection failed: {status.message}")
        return prompt_wireless_connection(screen), True
    if selection == "2":
        return screen.status(), False
    return DeviceStatus(False, None, "invalid mode; choose 1 or 2"), False


@dataclass
class RuntimeState:
    running: bool = False
    stopping: bool = False
    calibrating: bool = False


class Dashboard:
    def __init__(self) -> None:
        self._rendered_lines: list[str] | None = None
        self.values = {
            "ADB connection": "checking",
            "Live screen": "waiting",
            "Board detection": "not detected",
            "Recognized FEN": "-",
            "Current turn": "-",
            "Stockfish best move": "-",
            "Evaluation": "-",
            "Confidence": "-",
            "Move verification": "not started",
            "AI state": "PAUSED",
        }

    def _lines(self) -> list[str]:
        return [
            "ROBLOX CHESS AI — FULL AUTO",
            "=" * 60,
            *(
                f"{label:23}: {value}"
                for label, value in self.values.items()
            ),
            "-" * 60,
            "Controls: START | PAUSE | RESUME | STOP | CALIBRATE | WIRELESS",
        ]

    @property
    def prompt_row(self) -> int:
        return len(self._lines()) + 1

    def show(self) -> None:
        lines = self._lines()
        if self._rendered_lines is None:
            sys.stdout.write("\x1b[2J\x1b[H" + "\r\n".join(lines) + "\r\n")
            self._rendered_lines = lines
            sys.stdout.flush()
            return

        changed = [
            (row, line)
            for row, (line, previous) in enumerate(zip(lines, self._rendered_lines), 1)
            if line != previous
        ]
        if not changed:
            return
        sys.stdout.write("\x1b[s")
        for row, line in changed:
            sys.stdout.write(f"\x1b[{row};1H\x1b[2K{line}")
        sys.stdout.write("\x1b[u")
        self._rendered_lines = lines
        sys.stdout.flush()


def main() -> int:
    adb = shutil.which("adb") or "adb"
    screen = ScreenCapture(adb, config.ADB_SERIAL, config.WIRELESS_DEVICE_FILE)
    status, wireless_mode = select_initial_connection(screen)
    if not status.connected or status.serial is None:
        if wireless_mode:
            print(f"Wireless ADB unavailable: {status.message}")
            print("Enable Android Developer options > Wireless debugging.")
        else:
            print(f"USB ADB unavailable: {status.message}")
            print("Connect and authorize the phone with USB debugging.")
        return 2
    device_requires_calibration = wireless_mode or ":" in status.serial
    detector = BoardDetector(config.CALIBRATION_FILE, config.MIN_BOARD_SIDE)
    recognizer = PieceRecognizer(
        config.TEMPLATES_FILE,
        config.MIN_PIECE_CONFIDENCE,
        config.MIN_CONFIDENCE_MARGIN,
    )
    controller = MoveController(adb, status.serial)
    stockfish_path = find_stockfish()
    engine: ChessEngine | None = None
    if stockfish_path is not None:
        try:
            engine = ChessEngine(
                stockfish_path,
                config.ENGINE_THREADS,
                config.ENGINE_HASH_MB,
                config.ENGINE_DEPTH,
            )
            engine.start()
        except (OSError, RuntimeError, chess.engine.EngineError) as exc:
            print(f"Stockfish startup failed: {exc}")
            engine = None
    else:
        print(f"Stockfish not found. Put stockfish.exe in {config.ENGINE_DIR}")

    state = RuntimeState()
    commands: queue.Queue[str] = queue.Queue()
    wireless_results: queue.Queue[DeviceStatus] = queue.Queue()
    wireless_busy = threading.Event()
    dashboard = Dashboard()
    dashboard.values["ADB connection"] = f"connected ({status.serial})"
    dashboard.values["Stockfish best move"] = "ready" if engine else "unavailable"
    if device_requires_calibration:
        dashboard.values["Move verification"] = "wireless device; run CALIBRATE"

    def read_commands() -> None:
        while not state.stopping:
            sys.stdout.write(f"\x1b[{dashboard.prompt_row};1H\x1b[2K")
            sys.stdout.flush()
            try:
                command = input("Command> ").strip().upper()
            except EOFError:
                commands.put("STOP")
                return
            if command:
                if command == "WIRELESS":
                    wireless_busy.set()
                    commands.put("WIRELESS_START")
                    wireless_results.put(prompt_wireless_connection(screen))
                    commands.put("WIRELESS_FINISHED")
                    wireless_busy.clear()
                    continue
                commands.put(command)

    dashboard.show()
    threading.Thread(target=read_commands, daemon=True).start()
    current: chess.Board | None = None
    awaiting_reply = False
    flipped = False

    try:
        while not state.stopping:
            while not commands.empty():
                command = commands.get_nowait()
                if command in {"START", "RESUME"}:
                    if device_requires_calibration:
                        state.running = False
                        dashboard.values["AI state"] = "PAUSED — CALIBRATE required"
                    elif engine is None:
                        state.running = False
                        dashboard.values["AI state"] = "PAUSED — Stockfish unavailable"
                    else:
                        state.running = True
                        dashboard.values["AI state"] = "RUNNING"
                elif command == "PAUSE":
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED"
                elif command == "STOP":
                    state.running = False
                    state.stopping = True
                elif command == "CALIBRATE":
                    state.running = False
                    state.calibrating = True
                    detector.clear_automatic_cache()
                elif command == "WIRELESS_START":
                    state.running = False
                    dashboard.values["AI state"] = "WIRELESS SETUP — paused"
                elif command == "WIRELESS_FINISHED":
                    if not wireless_results.empty():
                        wireless_status = wireless_results.get_nowait()
                        if wireless_status.connected and wireless_status.serial:
                            previous_serial = screen.serial
                            screen.serial = wireless_status.serial
                            controller.serial = wireless_status.serial
                            dashboard.values["ADB connection"] = (
                                f"wireless connected ({wireless_status.serial})"
                            )
                            if previous_serial != wireless_status.serial:
                                detector.clear_automatic_cache()
                                current = None
                                awaiting_reply = False
                                device_requires_calibration = True
                                dashboard.values["Move verification"] = (
                                    "device changed; run CALIBRATE before START"
                                )
                                dashboard.values["AI state"] = "PAUSED — calibrate device"
                        else:
                            dashboard.values["ADB connection"] = wireless_status.message
                            dashboard.values["AI state"] = "PAUSED — wireless failed"
                else:
                    dashboard.values["Move verification"] = (
                        "Unknown command; use START, PAUSE, RESUME, STOP, CALIBRATE"
                    )

            if state.stopping:
                break
            if wireless_busy.is_set():
                dashboard.show()
                time.sleep(0.1)
                continue

            try:
                frame = screen.capture()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                dashboard.values["Live screen"] = f"capture error: {exc}"
                device_status = screen.status()
                dashboard.values["ADB connection"] = device_status.message
                dashboard.values["AI state"] = "PAUSED"
                state.running = False
                dashboard.show()
                time.sleep(config.POLL_INTERVAL_SECONDS)
                continue

            dashboard.values["Live screen"] = f"{frame.shape[1]}x{frame.shape[0]}"
            detection = detector.detect(frame)
            dashboard.values["Board detection"] = (
                f"{detection.method} ({detection.confidence:.0%})"
                if detection
                else "not detected — use CALIBRATE"
            )

            if state.calibrating:
                calibration_detection = detector.detect_automatic(frame)
                calibration_method = "automatic"
                if calibration_detection is None:
                    calibration_method = "manual fallback"
                    dashboard.values["Move verification"] = (
                        "auto-detect failed; select board area manually"
                    )
                    dashboard.show()
                    title = "Auto-detection failed; select board, then press ENTER"
                    preview, preview_scale = make_calibration_preview(frame)
                    selected_preview = cv2.selectROI(
                        title,
                        preview,
                        fromCenter=False,
                        showCrosshair=True,
                    )
                    cv2.destroyAllWindows()
                    px, py, preview_width, preview_height = map(int, selected_preview)
                    if preview_width and preview_height:
                        x = round(px / preview_scale)
                        y = round(py / preview_scale)
                        width = round(preview_width / preview_scale)
                        height = round(preview_height / preview_scale)
                        try:
                            detector.save_manual((x, y, width, height))
                            calibration_detection = detector.load_manual(frame)
                        except (OSError, ValueError) as exc:
                            dashboard.values["Move verification"] = (
                                f"manual calibration failed: {exc}"
                            )
                    else:
                        dashboard.values["Move verification"] = "calibration cancelled"

                if calibration_detection is not None:
                    try:
                        crops = detector.square_crops(frame, calibration_detection)
                        recognizer.clear()
                        for row in range(8):
                            for col in range(8):
                                recognizer.add_template(
                                    STARTING_LAYOUT[row][col],
                                    crops[(row, col)],
                                )
                        recognizer.save()
                        current = chess.Board()
                        awaiting_reply = False
                        device_requires_calibration = False
                        dashboard.values["Board detection"] = (
                            f"{calibration_detection.method} ({calibration_detection.confidence:.0%})"
                        )
                        dashboard.values["Move verification"] = (
                            f"{calibration_method} calibration saved; starting position assumed"
                        )
                    except (OSError, ValueError, cv2.error) as exc:
                        dashboard.values["Move verification"] = f"calibration failed: {exc}"
                state.calibrating = False
                dashboard.values["AI state"] = "PAUSED (calibrated; START required)"
                dashboard.show()
                continue

            if detection is None:
                state.running = False
                dashboard.values["AI state"] = "PAUSED"
                dashboard.show()
                time.sleep(config.POLL_INTERVAL_SECONDS)
                continue

            turns = (
                [chess.WHITE]
                if current is None
                else ([current.turn, not current.turn] if awaiting_reply else [current.turn])
            )
            observations = [
                observed_board(recognizer, detector, frame, detection, turn)
                for turn in turns
            ]
            confidence = max((item[2] for item in observations), default=0.0)
            valid_observations: list[tuple[chess.Board, str, float]] = [
                (board, fen, score)
                for board, fen, score in observations
                if board is not None
            ]
            dashboard.values["Confidence"] = f"{confidence:.0%}"
            if not valid_observations:
                state.running = False
                if recognizer.load_error:
                    dashboard.values["AI state"] = "PAUSED — recalibration needed"
                    dashboard.values["Move verification"] = recognizer.load_error
                else:
                    dashboard.values["AI state"] = "PAUSED — uncertain board"
                    dashboard.values["Move verification"] = observations[0][1] if observations else "no board read"
                dashboard.values["Recognized FEN"] = "UNCERTAIN"
                dashboard.show()
                time.sleep(config.POLL_INTERVAL_SECONDS)
                continue

            if current is None:
                observed, fen_or_error, _ = valid_observations[0]
                if observed.piece_map() != chess.Board().piece_map():
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED — calibrate initial position"
                    dashboard.values["Move verification"] = "expected standard starting layout"
                    dashboard.values["Recognized FEN"] = fen_or_error
                    dashboard.show()
                    time.sleep(config.POLL_INTERVAL_SECONDS)
                    continue
                current = observed
                if not current.is_valid():
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED — invalid position"
                    dashboard.show()
                    continue
                dashboard.values["Recognized FEN"] = fen_or_error
                dashboard.values["Current turn"] = "White"
            elif awaiting_reply:
                reply_position = None
                for observed, _, _ in valid_observations:
                    if current is None:
                        break
                    reply_position = find_opponent_reply(current, observed)
                    if reply_position is not None:
                        break
                if reply_position is None:
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED — unexpected position"
                    dashboard.values["Move verification"] = "opponent move mismatch"
                    dashboard.show()
                    time.sleep(config.POLL_INTERVAL_SECONDS)
                    continue
                if same_position(reply_position, current):
                    dashboard.values["Move verification"] = "waiting for opponent"
                    dashboard.values["Recognized FEN"] = current.fen()
                    dashboard.values["Current turn"] = "Black"
                    dashboard.show()
                    time.sleep(config.POLL_INTERVAL_SECONDS)
                    continue
                current = reply_position
                awaiting_reply = False
                dashboard.values["Recognized FEN"] = current.fen()
                dashboard.values["Current turn"] = "White"
                dashboard.values["Move verification"] = "opponent move recognized"
            else:
                observed = valid_observations[0][0]
                dashboard.values["Recognized FEN"] = observed.fen()
                dashboard.values["Current turn"] = "White" if observed.turn else "Black"
                if same_position(current, observed):
                    pass
                else:
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED — board changed unexpectedly"
                    dashboard.values["Move verification"] = "position mismatch"
                    dashboard.show()
                    time.sleep(config.POLL_INTERVAL_SECONDS)
                    continue

            if (
                state.running
                and engine is not None
                and current.turn == chess.WHITE
                and not current.is_game_over()
            ):
                dashboard.values["Recognized FEN"] = current.fen()
                try:
                    move, evaluation = engine.best_move(current)
                    dashboard.values["Stockfish best move"] = move.uci()
                    dashboard.values["Evaluation"] = evaluation
                    source = square_center(move.from_square, detection, flipped)
                    target = square_center(move.to_square, detection, flipped)
                    controller.move(source, target)
                    expected = current.copy(stack=False)
                    expected.push(move)
                    time.sleep(config.MOVE_SETTLE_SECONDS)
                    verify_frame = screen.capture()
                    verify_detection = detector.detect(verify_frame)
                    if verify_detection is None:
                        raise RuntimeError("board not found after move")
                    verified, detail, verify_confidence = observed_board(
                        recognizer,
                        detector,
                        verify_frame,
                        verify_detection,
                        expected.turn,
                    )
                    dashboard.values["Confidence"] = f"{verify_confidence:.0%}"
                    if verified is None or not same_position(verified, expected):
                        state.running = False
                        dashboard.values["AI state"] = "PAUSED — move not verified"
                        dashboard.values["Move verification"] = detail if verified is None else "board mismatch"
                    else:
                        current = expected
                        awaiting_reply = True
                        dashboard.values["Move verification"] = "verified; waiting for opponent"
                        dashboard.values["AI state"] = "RUNNING — waiting for opponent"
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    subprocess.SubprocessError,
                    chess.engine.EngineError,
                ) as exc:
                    state.running = False
                    dashboard.values["AI state"] = "PAUSED — action failed"
                    dashboard.values["Move verification"] = str(exc)

            dashboard.show()
            time.sleep(config.POLL_INTERVAL_SECONDS)
    finally:
        state.stopping = True
        if engine is not None:
            engine.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
