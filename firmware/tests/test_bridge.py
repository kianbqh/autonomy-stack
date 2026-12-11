"""Firmware <-> autonomy-stack bridge tests. Pure-Python checks always run; QEMU checks need
arm-none-eabi-gcc + qemu-system-arm (skipped otherwise). Run from the repo root:
  PYTHONPATH=. python -m pytest -q firmware/tests
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import imu_bridge as b  # noqa: E402

HAVE_TOOLCHAIN = shutil.which("arm-none-eabi-gcc") and shutil.which("qemu-system-arm")


def test_q14_coefficients_are_stable_lowpass():
    c = b.q14_lowpass()
    assert all(-32768 <= v <= 32767 for v in c.values())
    # DC gain of a low-pass is 1: (b0+b1+b2) / (1 + a1 + a2) in Q14
    gain = (c["b0"] + c["b1"] + c["b2"]) / (16384 + c["a1"] + c["a2"])
    assert abs(gain - 1.0) < 2e-3
    # poles inside the unit circle
    poles = np.roots([1, c["a1"] / 16384, c["a2"] / 16384])
    assert np.abs(poles).max() < 1


def test_model_matches_floating_point_filter_and_attenuates_noise():
    from scipy.signal import lfilter

    c = b.q14_lowpass()
    rng = np.random.default_rng(0)
    t = np.arange(2000) / b.HZ
    x = np.round((1000 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, 150, t.size))).astype(np.int64)
    y = b.biquad_q14_model(x, c)
    ref = lfilter([c["b0"] / 16384, c["b1"] / 16384, c["b2"] / 16384], [1, c["a1"] / 16384, c["a2"] / 16384], x)
    assert np.abs(y - ref).max() < 3  # fixed-point rounding only (counts of 1 mm/s^2)
    assert np.std(y[200:] - 1000 * np.sin(2 * np.pi * 0.5 * t[200:])) < np.std(x[200:] - 1000 * np.sin(2 * np.pi * 0.5 * t[200:]))


def test_parse_uart_rejects_truncated_stream():
    with pytest.raises(RuntimeError):
        b.parse_uart("IMU_BEGIN n=3 hz=100\nIMU 0 1\nIMU 1 2\n")
    assert list(b.parse_uart("IMU_BEGIN n=2 hz=100\nIMU 0 -5\nIMU 1 7\nIMU_END\n")) == [-5, 7]


@pytest.mark.skipif(not HAVE_TOOLCHAIN, reason="needs arm-none-eabi-gcc and qemu-system-arm")
def test_firmware_filter_matches_python_model_in_qemu(tmp_path):
    res = b.evaluate(seed=1, duration=6, out_dir=tmp_path)
    assert res["firmware_vs_python_model_mismatches"] == 0
    assert res["samples"] == 600
    a = res["accel_rmse_vs_truth_m_s2"]
    assert a["firmware_filtered"] < a["raw"]
    assert "RESULT drops isr=0 filter=0 accel_samples=600/600" in res["firmware_report"]
    assert any("RESULT PASS" in l for l in res["firmware_report"])
