from __future__ import annotations

import subprocess
import time


class MoveController:
    def __init__(self, adb_path: str, serial: str) -> None:
        self.adb_path = adb_path
        self.serial = serial

    def _tap(self, coordinate: tuple[int, int]) -> None:
        command = [
            self.adb_path,
            "-s",
            self.serial,
            "shell",
            "input",
            "tap",
            str(coordinate[0]),
            str(coordinate[1]),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"ADB tap failed: {result.stderr.strip() or result.returncode}")

    def move(
        self,
        source: tuple[int, int],
        target: tuple[int, int],
        selection_delay: float = 0.15,
    ) -> None:
        self._tap(source)
        time.sleep(selection_delay)
        self._tap(target)
