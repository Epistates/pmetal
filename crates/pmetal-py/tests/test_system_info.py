"""Tests for hardware telemetry helpers."""

from __future__ import annotations

import pmetal


def test_system_info_returns_device_summary():
    info = pmetal.system_info()
    assert isinstance(info, dict)
    for key in (
        "version",
        "platform",
        "arch",
        "has_metal4",
        "memory_active_bytes",
        "memory_peak_bytes",
        "memory_cache_bytes",
    ):
        assert key in info, f"missing key {key} in system_info()"
    assert isinstance(info["version"], str) and info["version"]
    assert isinstance(info["has_metal4"], bool)
    assert isinstance(info["memory_active_bytes"], int) and info["memory_active_bytes"] >= 0
