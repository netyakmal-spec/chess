from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
ENGINE_DIR = ROOT / "engine"
LOGS_DIR = ROOT / "logs"
CALIBRATION_FILE = ASSETS_DIR / "board.json"
TEMPLATES_FILE = ASSETS_DIR / "piece_templates.npz"
WIRELESS_DEVICE_FILE = ASSETS_DIR / "wireless_device.txt"

ADB_SERIAL = None
CAPTURE_TIMEOUT_SECONDS = 8
POLL_INTERVAL_SECONDS = 0.8
MOVE_SETTLE_SECONDS = 1.0
ENGINE_DEPTH = 8
ENGINE_THREADS = 1
ENGINE_HASH_MB = 32
MIN_PIECE_CONFIDENCE = 0.58
MIN_CONFIDENCE_MARGIN = 0.015
MIN_BOARD_SIDE = 160
CALIBRATION_PREVIEW_WIDTH = 360
STOCKFISH_PATHS = (
    ENGINE_DIR / "stockfish.exe",
    Path("C:/Stockfish/stockfish.exe"),
)

for _directory in (ASSETS_DIR, ENGINE_DIR, LOGS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
