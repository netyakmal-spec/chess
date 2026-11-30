from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DeviceStatus:
    connected: bool
    serial: str | None
    message: str


class ScreenCapture:
    """Take one on-demand ADB screenshot; no persistent capture process is spawned."""

    def __init__(
        self,
        adb_path: str | None = None,
        serial: str | None = None,
        wireless_device_file: str | Path | None = None,
    ) -> None:
        self.adb_path = adb_path or shutil.which("adb") or "adb"
        self.serial = serial
        self.wireless_device_file = (
            Path(wireless_device_file) if wireless_device_file is not None else None
        )

    @staticmethod
    def validate_endpoint(endpoint: str) -> str:
        host, separator, port_text = endpoint.strip().rpartition(":")
        if not separator or not host or not port_text.isdigit():
            raise ValueError("Use Android Wireless debugging address in IP:port format")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        try:
            ip_address(host)
        except ValueError as exc:
            raise ValueError("Wireless debugging host must be an IPv4 or IPv6 address") from exc
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ValueError("ADB port must be between 1 and 65535")
        return endpoint.strip()

    def connect_wireless(self, endpoint: str) -> DeviceStatus:
        endpoint = self.validate_endpoint(endpoint)
        try:
            result = subprocess.run(
                [self.adb_path, "connect", endpoint],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return DeviceStatus(False, endpoint, f"ADB connect failed: {exc}")
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            return DeviceStatus(False, endpoint, f"ADB connect failed: {detail}")

        try:
            connected = endpoint in self.list_devices()
        except (OSError, subprocess.SubprocessError) as exc:
            return DeviceStatus(False, endpoint, f"Could not verify ADB connection: {exc}")
        if not connected:
            detail = result.stdout.strip() or "device not listed by adb"
            return DeviceStatus(False, endpoint, f"ADB did not connect: {detail}")

        self.serial = endpoint
        if self.wireless_device_file is not None:
            self.wireless_device_file.parent.mkdir(parents=True, exist_ok=True)
            self.wireless_device_file.write_text(endpoint, encoding="utf-8")
        return DeviceStatus(True, endpoint, "wireless connected")

    def pair_wireless(
        self,
        pairing_endpoint: str,
        pairing_code: str,
        connect_endpoint: str,
    ) -> DeviceStatus:
        pairing_endpoint = self.validate_endpoint(pairing_endpoint)
        if not pairing_code.isdigit() or len(pairing_code) != 6:
            raise ValueError("Android pairing code must contain exactly six digits")
        connect_endpoint = self.validate_endpoint(connect_endpoint)
        try:
            result = subprocess.run(
                [self.adb_path, "pair", pairing_endpoint],
                input=f"{pairing_code}\n",
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return DeviceStatus(False, None, f"ADB pairing failed: {exc}")
        if result.returncode:
            detail = (result.stderr.strip() or result.stdout.strip()).replace(
                pairing_code,
                "[redacted]",
            )
            return DeviceStatus(False, None, f"ADB pairing failed: {detail}")
        return self.connect_wireless(connect_endpoint)

    def saved_wireless_endpoint(self) -> str | None:
        if self.wireless_device_file is None or not self.wireless_device_file.is_file():
            return None
        try:
            return self.validate_endpoint(
                self.wireless_device_file.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None

    def list_devices(self) -> list[str]:
        result = subprocess.run(
            [self.adb_path, "devices"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return [
            fields[0]
            for line in result.stdout.splitlines()[1:]
            if len(fields := line.split()) >= 2 and fields[1] == "device"
        ]

    def status(self) -> DeviceStatus:
        try:
            devices = self.list_devices()
        except (OSError, subprocess.SubprocessError) as exc:
            return DeviceStatus(False, None, f"ADB error: {exc}")

        if self.serial:
            if self.serial in devices:
                return DeviceStatus(True, self.serial, "connected")
            return DeviceStatus(False, self.serial, "configured device unavailable")
        if len(devices) == 1:
            return DeviceStatus(True, devices[0], "connected")
        if not devices:
            return DeviceStatus(False, None, "no authorized devices")
        return DeviceStatus(False, None, "multiple devices; set ADB_SERIAL")

    def capture(self) -> np.ndarray:
        serial = self.serial
        if serial is None:
            status = self.status()
            if not status.connected or status.serial is None:
                raise RuntimeError(status.message)
            serial = status.serial
            self.serial = serial
        last_error = "ADB returned an empty or invalid PNG screenshot"
        for attempt in range(2):
            try:
                result = subprocess.run(
                    [self.adb_path, "-s", serial, "exec-out", "screencap", "-p"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=8,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                last_error = f"ADB screenshot failed: {exc}"
            else:
                if result.returncode:
                    detail = result.stderr.decode(errors="replace").strip()
                    last_error = f"ADB screenshot failed: {detail or result.returncode}"
                else:
                    try:
                        frame = cv2.imdecode(
                            np.frombuffer(result.stdout, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                    except cv2.error:
                        frame = None
                    if frame is not None:
                        return frame
                    last_error = "ADB returned an empty or invalid PNG screenshot"
            if attempt == 0:
                time.sleep(0.2)
        raise RuntimeError(last_error)
