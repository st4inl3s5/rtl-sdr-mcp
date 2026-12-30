"""Hardware-free tests for the signal processing helpers."""
import numpy as np
import pytest

import sdr_mcp as s


def test_band_of_prefers_most_specific():
    assert s.band_of(100.1) == "FM broadcast (WFM)"
    assert s.band_of(926).split(" | ")[0].startswith("ISM 915") and "GSM/LTE 900 downlink" in s.band_of(926)
    assert s.band_of(433.92).startswith("ISM 433")
    assert s.band_of(145.8).startswith("amateur 2 m")
    assert s.band_of(5000) == "unknown"


def test_parse_rtl_power_splits_sweeps_on_wraparound():
    rows = []
    for t in ("10:00:00", "10:00:05"):
        rows.append(f"2026-01-01, {t}, 100000000, 101000000, 250000, 1, 1.0, 2.0, 3.0, 4.0")
        rows.append(f"2026-01-01, {t}, 101000000, 102000000, 250000, 1, 5.0, 6.0, 7.0, 8.0")
    sweeps = s.parse_rtl_power("\n".join(rows))
    assert len(sweeps) == 2
    _, f, p = sweeps[0]
    assert len(f) == 8 and f[0] == 100e6 and p[-1] == 8.0


def test_find_peaks_detects_carriers():
    f = np.linspace(400e6, 410e6, 2000)
    p = np.random.default_rng(0).normal(-30, 0.5, f.size)
    p[500:505] += 25
    p[1500] += 15
    peaks, _ = s.find_peaks(f, p, thresh_db=7)
    found = sorted(round(x["peak_mhz"], 1) for x in peaks)
    assert found == [402.5, 407.5]
    assert peaks[0]["snr_db"] > peaks[1]["snr_db"]


def test_analyze_iq_measures_tone_offset_and_bursts():
    fs, center, tune = 2.048e6, 434.0e6, 434.0e6 - 512e3
    t = np.arange(int(fs * 1.0)) / fs
    tone = np.exp(2j * np.pi * (512e3 + 20e3) * t)  # +20 kHz from center
    gate = ((t % 0.25) < 0.1).astype(float)          # 4 bursts, 40 % duty
    rng = np.random.default_rng(1)
    iq = 20 * tone * gate + rng.normal(0, 1, t.size) + 1j * rng.normal(0, 1, t.size)
    _, _, _, st = s.analyze_iq(iq, fs, tune, center, 200e3)
    assert abs(st["strongest_offset_khz"] - 20) < 2
    assert 0.3 < st["active_time_fraction"] < 0.5
    assert st["bursts_count"] == 4


def test_analyze_iq_reports_strongest_peaks():
    fs, center, tune = 2.048e6, 434.0e6, 434.0e6 - 512e3
    t = np.arange(int(fs * 0.5)) / fs
    rng = np.random.default_rng(2)
    iq = (10 * np.exp(2j * np.pi * (512e3 + 15.625e3) * t)
          + 5 * np.exp(2j * np.pi * (512e3 - 31.25e3) * t)
          + rng.normal(0, 1, t.size) + 1j * rng.normal(0, 1, t.size))
    _, _, _, st = s.analyze_iq(iq, fs, tune, center, 200e3)
    offsets = [round(p["offset_khz"], 1) for p in st["peaks"][:2]]
    assert any(abs(o - 15.5) < 1.0 for o in offsets)
    assert any(abs(o + 31.0) < 1.0 for o in offsets)
    assert all(p["snr_db"] > 6 for p in st["peaks"][:2])
    assert all(p["band"].startswith("ISM 433") for p in st["peaks"][:2])


def test_activity_channels_flags_intermittent():
    f = np.linspace(433e6, 435e6, 400)
    M = np.full((20, 400), -40.0)
    M[:, 100] += 30          # always on
    M[3, 300] += 20          # one burst
    M[11, 300] += 20         # another burst
    chans, _ = s.activity_channels(f, M, [f"t{i}" for i in range(20)], 8)
    kinds = {round(c["freq_mhz"], 2): c["kind"] for c in chans}
    assert kinds[round(f[300] / 1e6, 2)] == "intermittent"
    assert kinds[round(f[100] / 1e6, 2)] == "continuous"


def test_write_wav_decimates(tmp_path):
    audio = np.sin(np.arange(32000) / 10) * 1000
    a, rate = s.write_wav(tmp_path / "x.wav", audio, 32000)
    assert rate == 16000 and len(a) == 16000
    assert (tmp_path / "x.wav").stat().st_size > 32000


def test_server_registers_tools():
    import asyncio
    mcp = s.build_server()
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"sdr_info", "spectrum_sweep", "waterfall", "listen", "activity_monitor",
            "decode_devices", "satellite_passes", "record_iq", "scan_band",
            "demod_iq", "demod_digital"} <= names


def test_demodulate_iq_analog_am_and_fm():
    fs = 240e3
    t = np.arange(int(fs * 0.5)) / fs
    f_audio = 1000.0
    msg = np.sin(2 * np.pi * f_audio * t)

    # AM at +25 kHz offset
    iq_am = ((1.0 + 0.6 * msg) * np.exp(2j * np.pi * 25e3 * t)).astype(np.complex64)
    a_am, rate_am, meta_am = s.demodulate_iq_analog(iq_am, fs, offset_hz=25e3, mode="am", bw_hz=12e3)
    freqs_am = np.fft.rfftfreq(a_am.size, d=1.0 / rate_am)
    dom_am = freqs_am[np.argmax(np.abs(np.fft.rfft(a_am * np.hanning(a_am.size))))]
    assert meta_am["mode"] == "am"
    assert abs(dom_am - f_audio) < 40.0

    # NFM at -20 kHz offset (deviation 3 kHz)
    phase = 2 * np.pi * (3e3 / f_audio) * (-np.cos(2 * np.pi * f_audio * t))
    iq_fm = np.exp(1j * (2 * np.pi * (-20e3) * t + phase)).astype(np.complex64)
    a_fm, rate_fm, meta_fm = s.demodulate_iq_analog(iq_fm, fs, offset_hz=-20e3, mode="nfm", bw_hz=16e3)
    freqs_fm = np.fft.rfftfreq(a_fm.size, d=1.0 / rate_fm)
    dom_fm = freqs_fm[np.argmax(np.abs(np.fft.rfft(a_fm * np.hanning(a_fm.size))))]
    assert meta_fm["mode"] == "nfm"
    assert abs(dom_fm - f_audio) < 40.0


def test_demodulate_iq_analog_am_zero_offset():
    fs = 240e3
    t = np.arange(int(fs * 0.5)) / fs
    f_audio = 1000.0
    msg = np.sin(2 * np.pi * f_audio * t)
    # Centered AM (0 Hz offset): mean removal would strip the carrier and double f_audio to 2 kHz
    iq_am = (1.0 + 0.5 * msg).astype(np.complex64)
    a_am, rate_am, meta_am = s.demodulate_iq_analog(iq_am, fs, offset_hz=0.0, mode="am", bw_hz=12e3)
    freqs_am = np.fft.rfftfreq(a_am.size, d=1.0 / rate_am)
    dom_am = freqs_am[np.argmax(np.abs(np.fft.rfft(a_am * np.hanning(a_am.size))))]
    assert meta_am["mode"] == "am"
    assert abs(dom_am - f_audio) < 40.0


def test_demodulate_iq_analog_wfm():
    fs = 480e3
    t = np.arange(int(fs * 0.4)) / fs
    f_audio = 1000.0
    dev = 75e3
    phase = 2 * np.pi * (dev / f_audio) * (-np.cos(2 * np.pi * f_audio * t))
    iq_wfm = np.exp(1j * phase).astype(np.complex64)
    a_wfm, rate_wfm, meta_wfm = s.demodulate_iq_analog(iq_wfm, fs, offset_hz=0.0, mode="wfm", bw_hz=180e3)
    freqs_wfm = np.fft.rfftfreq(a_wfm.size, d=1.0 / rate_wfm)
    dom_wfm = freqs_wfm[np.argmax(np.abs(np.fft.rfft(a_wfm * np.hanning(a_wfm.size))))]
    assert meta_wfm["mode"] == "wfm"
    assert abs(dom_wfm - f_audio) < 40.0


def test_load_cu8_roundtrip_and_size_limit(tmp_path):
    p = tmp_path / "sample.cu8"
    # [I0, Q0, I1, Q1] -> (127.5, 127.5) ~ 0, (255, 0) ~ (1, -1)
    np.array([128, 128, 255, 0], dtype=np.uint8).tofile(p)
    iq = s.load_cu8(p)
    assert iq.dtype == np.complex64 and iq.size == 2
    assert abs(iq[0]) < 0.02
    assert abs(iq[1].real - 1.0) < 0.02 and abs(iq[1].imag + 1.0) < 0.02
    with pytest.raises(FileNotFoundError):
        s.load_cu8(tmp_path)
    with pytest.raises(ValueError, match="safety limit"):
        s.load_cu8(p, max_bytes=2)


def test_demodulate_iq_analog_usb_lsb_cw():
    fs = 64e3
    t = np.arange(int(fs * 0.4)) / fs

    # USB: tone at +1200 Hz should demodulate cleanly near 1200 Hz
    iq_usb = np.exp(2j * np.pi * 1200.0 * t).astype(np.complex64)
    a_usb, rate, _ = s.demodulate_iq_analog(iq_usb, fs, mode="usb", bw_hz=2700.0)
    dom_usb = np.fft.rfftfreq(a_usb.size, 1.0 / rate)[np.argmax(np.abs(np.fft.rfft(a_usb * np.hanning(a_usb.size))))]
    assert abs(dom_usb - 1200.0) < 60.0

    # LSB: tone at -1200 Hz should demodulate cleanly near 1200 Hz
    iq_lsb = np.exp(2j * np.pi * -1200.0 * t).astype(np.complex64)
    a_lsb, rate, _ = s.demodulate_iq_analog(iq_lsb, fs, mode="lsb", bw_hz=2700.0)
    dom_lsb = np.fft.rfftfreq(a_lsb.size, 1.0 / rate)[np.argmax(np.abs(np.fft.rfft(a_lsb * np.hanning(a_lsb.size))))]
    assert abs(dom_lsb - 1200.0) < 60.0

    # CW: carrier at 0 Hz mixes to 700 Hz beat tone
    iq_cw = np.ones_like(t, dtype=np.complex64)
    a_cw, rate, _ = s.demodulate_iq_analog(iq_cw, fs, mode="cw", bw_hz=800.0)
    dom_cw = np.fft.rfftfreq(a_cw.size, 1.0 / rate)[np.argmax(np.abs(np.fft.rfft(a_cw * np.hanning(a_cw.size))))]
    assert abs(dom_cw - 700.0) < 40.0


def test_demodulate_iq_digital_ook():
    fs = 240e3
    baud = 2000
    spb = int(fs / baud)
    pattern = "1010110010110101"
    idle = np.zeros(spb * 12, dtype=np.float32)
    wave = np.repeat(np.array([int(c) for c in pattern], dtype=np.float32), spb)
    env = np.concatenate([idle, wave, idle])
    t = np.arange(env.size) / fs
    rng = np.random.default_rng(7)
    iq = (env * np.exp(2j * np.pi * 15e3 * t) + 0.02 * (rng.normal(size=t.size) + 1j * rng.normal(size=t.size))).astype(np.complex64)

    stats, bb, bits_wave, ch_fs = s.demodulate_iq_digital(iq, fs, offset_hz=15e3, mode="auto", bw_hz=40e3)
    assert stats["mode_detected"] == "ook"
    assert abs(stats["baud_rate"] - baud) / baud < 0.15
    assert stats["bursts_count"] >= 1
    assert stats["bursts"][0]["bits"] == pattern
    img = s.plot_digital_demod(bb, bits_wave, ch_fs, "ook", "test ook")
    assert img[:4] == b"\x89PNG"


def test_demodulate_iq_digital_fsk():
    fs = 240e3
    baud = 2400
    spb = int(fs / baud)
    dev = 10e3
    pattern = "1010110011100101"
    sym = np.repeat(np.array([1.0 if c == "1" else -1.0 for c in pattern], dtype=np.float64), spb)
    # 2x pattern so plenty of transitions exist
    sym = np.concatenate([sym, sym])
    phase = 2 * np.pi * np.cumsum(sym * dev) / fs
    rng = np.random.default_rng(8)
    iq = (np.exp(1j * phase) + 0.03 * (rng.normal(size=sym.size) + 1j * rng.normal(size=sym.size))).astype(np.complex64)

    stats, bb, bits_wave, ch_fs = s.demodulate_iq_digital(iq, fs, offset_hz=0.0, mode="auto", bw_hz=60e3)
    assert stats["mode_detected"] == "fsk"
    assert abs(stats["fsk_deviation_khz"] - 10.0) < 2.5
    assert abs(stats["baud_rate"] - baud) / baud < 0.15
    assert pattern in stats["bursts"][0]["bits"]
    img = s.plot_digital_demod(bb, bits_wave, ch_fs, "fsk", "test fsk")
    assert img[:4] == b"\x89PNG"


def test_demodulate_iq_digital_rejects_noise():
    fs = 240e3
    rng = np.random.default_rng(42)
    n = int(fs * 0.5)
    iq = (0.15 * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)
    for m in ("auto", "ook", "fsk"):
        stats, bb, bits_wave, ch_fs = s.demodulate_iq_digital(iq, fs, mode=m, bw_hz=80e3)
        assert stats["signal_detected"] is False
        assert stats["mode_detected"] == "none"
        assert stats["bursts_count"] == 0
        assert stats["bursts"] == []
        assert stats["baud_rate"] is None
    img = s.plot_digital_demod(bb, bits_wave, ch_fs, "none", "noise test")
    assert img[:4] == b"\x89PNG"


def test_demodulate_iq_digital_short_ook_burst():
    fs = 240e3
    baud = 1000
    spb = int(fs / baud)
    pattern = "1010110010110101"  # 16 ms burst inside 2.0 s (~0.8% duty)
    total = int(fs * 2.0)
    env = np.zeros(total, dtype=np.float32)
    start = int(fs * 0.9)
    wave = np.repeat(np.array([int(c) for c in pattern], dtype=np.float32), spb)
    env[start: start + wave.size] = wave
    t = np.arange(total) / fs
    rng = np.random.default_rng(99)
    iq = (env * np.exp(2j * np.pi * 10e3 * t) + 0.03 * (rng.normal(size=total) + 1j * rng.normal(size=total))).astype(np.complex64)

    stats, _, _, _ = s.demodulate_iq_digital(iq, fs, offset_hz=10e3, mode="auto", bw_hz=40e3)
    assert stats["signal_detected"] is True
    assert stats["mode_detected"] == "ook"
    assert stats["bursts_count"] == 1
    assert stats["bursts"][0]["bits"] == pattern


def test_demodulate_iq_digital_sparse_ook_burst():
    # 3.0 s @ 2.4 MSPS with a single 16-bit 2 kbaud frame (~8 ms, ~0.27% duty) at +15 kHz offset
    fs = 2.4e6
    baud = 2000
    spb = int(fs / baud)
    pattern = "1010110010110101"
    total = int(fs * 3.0)
    env = np.zeros(total, dtype=np.float32)
    start = int(fs * 1.4)
    wave = np.repeat(np.array([int(c) for c in pattern], dtype=np.float32), spb)
    env[start: start + wave.size] = wave
    t = np.arange(total, dtype=np.float64) / fs
    rng = np.random.default_rng(101)
    noise = 0.02 * (rng.normal(size=total).astype(np.float32) + 1j * rng.normal(size=total).astype(np.float32))
    iq = (env * np.exp(2j * np.pi * 15e3 * t)).astype(np.complex64) + noise

    stats, _, _, _ = s.demodulate_iq_digital(iq, fs, offset_hz=15e3, mode="auto", bw_hz=40e3)
    assert stats["signal_detected"] is True
    assert stats["mode_detected"] == "ook"
    assert abs(stats["baud_rate"] - baud) / baud < 0.15
    assert stats["bursts_count"] == 1
    assert stats["bursts"][0]["bits"] == pattern
    assert stats["bursts"][0]["truncated"] is False


def test_demodulate_iq_digital_long_capture_sparse_ook():
    # 10.0 s capture with a single 16-bit 2 kbaud frame (~8 ms, ~0.045% ON duty — below p99.9)
    fs = 240e3
    baud = 2000
    spb = int(fs / baud)
    pattern = "1010110010110101"
    total = int(fs * 10.0)
    env = np.zeros(total, dtype=np.float32)
    start = int(fs * 5.0)
    wave = np.repeat(np.array([int(c) for c in pattern], dtype=np.float32), spb)
    env[start: start + wave.size] = wave
    t = np.arange(total, dtype=np.float64) / fs
    rng = np.random.default_rng(103)
    noise = 0.02 * (rng.normal(size=total).astype(np.float32) + 1j * rng.normal(size=total).astype(np.float32))
    iq = (env * np.exp(2j * np.pi * 15e3 * t)).astype(np.complex64) + noise

    stats, _, _, _ = s.demodulate_iq_digital(iq, fs, offset_hz=15e3, mode="auto", bw_hz=40e3)
    assert stats["signal_detected"] is True
    assert stats["mode_detected"] == "ook"
    assert abs(stats["baud_rate"] - baud) / baud < 0.15
    assert stats["bursts_count"] == 1
    assert stats["bursts"][0]["bits"] == pattern


def test_demodulate_iq_digital_long_continuous_fsk():
    # 3.0 s continuous 2-FSK @ 2400 baud = 7200 bits (> 2048 cap)
    fs = 240e3
    baud = 2400
    spb = int(fs / baud)
    dev = 10e3
    pattern = "1010110011100101"
    reps = int(np.ceil((fs * 3.0) / (len(pattern) * spb)))
    sym = np.repeat(np.array([1.0 if c == "1" else -1.0 for c in pattern * reps], dtype=np.float64), spb)
    sym = sym[: int(fs * 3.0)]
    phase = 2 * np.pi * np.cumsum(sym * dev) / fs
    rng = np.random.default_rng(102)
    iq = (np.exp(1j * phase) + 0.03 * (rng.normal(size=sym.size) + 1j * rng.normal(size=sym.size))).astype(np.complex64)

    stats, _, _, _ = s.demodulate_iq_digital(iq, fs, offset_hz=0.0, mode="auto", bw_hz=60e3)
    assert stats["signal_detected"] is True
    assert stats["mode_detected"] == "fsk"
    assert stats["bursts_count"] >= 1
    b0 = stats["bursts"][0]
    assert b0["truncated"] is True
    assert b0["total_bits"] > 2048
    assert b0["bit_count"] == 2048
    assert len(b0["bits"]) == 2048
    assert pattern in b0["bits"]


def test_scan_tv_channels_flags_analog_and_wideband():
    f = np.arange(470e6, 790e6, 80e3)
    rng = np.random.default_rng(4)
    p = rng.normal(-80, 0.6, f.size)
    # analog channel 30 (542-550 MHz): vision carrier 543.25, sound 548.75, a few sidebands
    for freq, amp in [(543.25e6, 35), (543.265625e6, 14), (543.234375e6, 12), (548.75e6, 18)]:
        p[np.argmin(abs(f - freq))] += amp
    wide = (f >= 566e6) & (f < 574e6)  # channel 33, flat 8 MHz block
    p[wide] += 12
    chans, _ = s.scan_tv_channels(f, p, threshold_db=8)
    by = {c["channel"]: c for c in chans}
    assert 30 in by and 33 in by
    assert by[30]["hint"].startswith("analog TV")
    assert by[30]["vision_snr_db"] > 20 and by[30]["sound_snr_db"] > 10
    assert by[33]["hint"].startswith("wideband")


def test_hardware_retries_after_missing_device(monkeypatch):
    class Result:
        def __init__(self, out):
            self.stdout, self.stderr = out, ""

    monkeypatch.setattr(s, "_HW", None)
    monkeypatch.setattr(s, "tool_path", lambda name: name)
    replies = [
        Result("No supported devices found.\n"),
        Result("Using device 0: Generic\nFound Fitipower FC0013 tuner\nSupported gain values (2): -9.9 19.7\n"),
    ]
    monkeypatch.setattr(s.subprocess, "run", lambda *a, **k: replies.pop(0))
    assert s.hardware().get("error") == "no RTL-SDR device found"
    hw = s.hardware()
    assert hw["tuner"] == "Fitipower FC0013" and "error" not in hw


def test_check_freq_surfaces_device_error(monkeypatch):
    monkeypatch.setattr(s, "_HW", {"error": "no RTL-SDR device found", "range_mhz": [24, 1766]})
    with pytest.raises(RuntimeError, match="no RTL-SDR device found"):
        s.check_freq(495.0)
