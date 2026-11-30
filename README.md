# Chess AI — Full Auto

Python/OpenCV chess-board reader and Android ADB controller. The app is deliberately
fail-closed: no move is sent until the user enters `START`, the board is recognized
without uncertain squares, the FEN is legal, and Stockfish returns a legal move.
After a move, the application reads the board again and compares every piece square
with the expected position. It pauses on any mismatch.

## Requirements

- Windows, Python 3.10+, OpenCV, NumPy, python-chess
- Android USB debugging enabled and an authorized device visible to `adb devices`
- Wireless ADB is supported through Android's **Wireless debugging** pairing flow
- Stockfish executable at `engine/stockfish.exe` or `C:\Stockfish\stockfish.exe`

Download a Windows Stockfish build from the official Stockfish website and place it
at `engine/stockfish.exe` (or `C:\Stockfish\stockfish.exe`). The executable is not
stored in this repository. The engine is configured for 1 thread, 32 MB hash, and
search depth 8. A startup or move test must return a legal UCI move before automatic
control is enabled.

Install only missing packages in your environment:

```powershell
python -m pip install -r requirements.txt
```

Run:

```powershell
python main.py
```

At startup, choose a connection mode:

1. **Wireless debugging** — reconnect to the saved endpoint or pair/connect over Wi-Fi.
2. **USB debugging** — use the currently authorized USB device.

In VS Code, open the project folder and select **Python: Chess AI** in the
Run and Debug panel (or press F5). This launch configuration runs `main.py` with
the project's `.venv`; it does not try to debug `README.md`. To run without the
debugger, use **Terminal > Run Build Task... > Chess AI** (Ctrl+Shift+B).

If the terminal shows `debugpy ... README.md` or a Markdown `SyntaxError`, stop the
current run with Shift+F5 and start the project task above. Alternatively, run
this directly in PowerShell:

```powershell
& .\.venv\Scripts\python.exe .\main.py
```

## Controls

The terminal dashboard stays in place and only redraws rows whose values changed,
so capture polling does not append repeated status blocks.

The board-selection window uses a downscaled preview, so the screenshot is easier
to place on screen. Selection coordinates are automatically scaled back to the
original ADB resolution before board sampling or tap control.

Device-specific calibration templates and the saved wireless endpoint stay local
and are excluded from Git. Run `CALIBRATE` and configure the connection again after
cloning the project.

Board detection first searches automatically for chessboard corners, then for a
full 8x8 alternating-color grid with consistent contrast across every row and
column, and finally tries square contours. A saved manual rectangle is used only
if automatic detection fails; use `CALIBRATE` to save or replace that fallback.

- `CALIBRATE`: automatically find the board and sample the 32 standard pieces and
  32 empty squares while the standard initial position is displayed. If automatic
  board detection fails, a smaller manual selection window is shown as fallback.
  If the dashboard says the piece templates are outdated, run `CALIBRATE` again
  once to replace the old template format before starting.
- `START`: explicitly authorize automatic play as White until paused or stopped.
- `RESUME`: continue after a manual pause; after a verified move, the app waits for
  the opponent's legal reply and continues automatically.
- `PAUSE`: pause before another move.
- `STOP`: quit.
- `WIRELESS`: pause the AI and pair a device or connect to a device already paired
  over the same Wi-Fi network. The six-digit pairing code is entered invisibly and
  is never saved; only the device IP and connection port are stored for reconnect.

For wireless setup, enable **Developer options > Wireless debugging** on Android
and keep the phone and computer on the same network. Select **Pair device with
pairing code** and enter its pairing address, hidden six-digit code, then the
separate device IP:port shown on the Wireless debugging page. If pairing was
already completed, choose **Connect** and enter only the device IP:port. With no
ADB device connected when the app starts, it will try the saved wireless endpoint
and then offer the same setup prompt.

The starting calibration assumes White is at the bottom and the displayed board is
the standard starting position. If the board is rotated or uses a different visual
theme, the conservative recognizer may report uncertainty; recalibrate rather than
lowering confidence thresholds. Castling rights are not inferred from pixels and
are therefore disabled in the generated FEN. Screen orientation changes, promotion,
draw dialogs, and game-over UI require manual handling.

The application does not launch scrcpy or keep a separate capture process alive.
It requests one ADB screenshot per polling cycle to reduce CPU and memory overhead.
