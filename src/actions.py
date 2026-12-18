from __future__ import annotations

from ctypes import POINTER, cast
import comtypes
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


class AudioController:
    """Controls Windows master output volume via Pycaw with COM lifecycle safety."""

    def __init__(self, dry_run: bool = True) -> None:
        self.dry_run = bool(dry_run)
        self._com_initialized = False
        self._endpoint = None
        self._device = None

        if not self.dry_run:
            self._init_endpoint()

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def _init_endpoint(self) -> None:
        comtypes.CoInitialize()
        self._com_initialized = True

        device = AudioUtilities.GetSpeakers()
        self._device = device

        # Modern Pycaw exposes EndpointVolume directly; older releases use Activate().
        endpoint = getattr(device, "EndpointVolume", None)
        if endpoint is None:
            interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            endpoint = cast(interface, POINTER(IAudioEndpointVolume))
        self._endpoint = endpoint

    def get_volume(self) -> float | None:
        if self.dry_run or self._endpoint is None:
            return None
        try:
            if hasattr(self._endpoint, "GetMasterVolumeLevelScalar"):
                return self._clamp01(self._endpoint.GetMasterVolumeLevelScalar())
            if hasattr(self._device, "volume_percent"):
                return self._clamp01(float(self._device.volume_percent) / 100.0)
        except Exception as exc:
            print(f"[AudioController] get_volume failed: {exc}")
        return None

    def set_volume(self, level: float) -> None:
        clamped = self._clamp01(level)
        if self.dry_run:
            return
        if self._endpoint is None:
            self._init_endpoint()

        try:
            if hasattr(self._endpoint, "SetMasterVolumeLevelScalar"):
                self._endpoint.SetMasterVolumeLevelScalar(clamped, None)
            elif self._device is not None and hasattr(self._device, "volume_percent"):
                self._device.volume_percent = clamped * 100.0
        except Exception as exc:
            print(f"[AudioController] set_volume failed: {exc}")

    def close(self) -> None:
        self._endpoint = None
        self._device = None
        if self._com_initialized:
            comtypes.CoUninitialize()
            self._com_initialized = False