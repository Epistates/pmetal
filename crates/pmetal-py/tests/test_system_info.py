"""Tests for hardware telemetry helpers."""

from __future__ import annotations

import pmetal
import pytest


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
    assert info["total_memory_bytes"] > 0
    assert isinstance(info["memory_active_bytes"], int) and info["memory_active_bytes"] >= 0


def test_missing_device_raises_without_aborting(tiny_model):
    info = pmetal.system_info()
    if "error" not in info:
        pytest.skip("requires a host without an MLX device")
    assert info["metal_available"] is False
    with pytest.raises(pmetal.BackendError):
        pmetal.Model.load(tiny_model)
    assert pmetal.Tokenizer.from_pretrained(tiny_model).encode("the cat")
