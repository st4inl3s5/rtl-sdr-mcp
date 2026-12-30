#!/usr/bin/env python3
"""rtl-sdr-mcp: give an LLM agent a real radio.

An MCP server that exposes an RTL-SDR dongle as tools: spectrum sweeps, waterfalls
(returned as images the model can look at), demodulated audio with speech-to-text,
activity monitoring over time, ISM device decoding and satellite pass prediction.

Run:  sdr-mcp            (stdio MCP server)
"""
from __future__ import annotations

import asyncio
import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- configuration

DATA = Path(os.environ.get("SDR_DATA_DIR", Path.home() / "rtl-sdr-mcp-data")).expanduser()
DEVICE = os.environ.get("SDR_DEVICE", "0")
PPM = float(os.environ.get("SDR_PPM", "0") or 0)
WHISPER_CLI = os.environ.get("WHISPER_CLI")
WHISPER_MODEL = Path(os.environ.get("WHISPER_MODEL", Path.home() / ".cache/whisper/ggml-small.bin")).expanduser()
LAT = os.environ.get("SDR_LAT")
LON = os.environ.get("SDR_LON")

# Approximate usable ranges (MHz) for common RTL-SDR tuners.
TUNER_RANGES = {
    "R820T": (24, 1766), "R828D": (24, 1766), "R860": (24, 1766),
    "E4000": (52, 2200), "FC0013": (22, 1100), "FC0012": (22, 948), "FC2580": (146, 924),
}

# Coarse band plan (ITU Region 1 flavoured, with a few worldwide allocations).
BANDS = [
    (26.96, 27.41, "CB radio 27 MHz (AM/FM)"), (28.0, 29.7, "amateur 10 m"),
    (50.0, 54.0, "amateur 6 m"), (65.9, 74.0, "OIRT FM broadcast (legacy)"),
    (87.5, 108.0, "FM broadcast (WFM)"), (108.0, 118.0, "aviation navigation VOR/ILS"),
    (118.0, 137.0, "aviation voice (AM)"), (137.0, 138.0, "weather satellites (Meteor-M LRPT 137.9)"),
    (144.0, 148.0, "amateur 2 m (FM, APRS 144.39/144.80, ISS 145.80)"), (148.0, 156.0, "land mobile (NFM)"),
    (156.0, 162.1, "marine VHF (NFM)"), (162.4, 162.55, "NOAA weather radio (US)"),
    (162.1, 174.0, "land mobile, railway, taxi (NFM)"), (174.0, 230.0, "DAB / TV band III"),
    (380.0, 400.0, "TETRA / public safety (digital)"), (400.0, 406.0, "radiosondes (weather balloons)"),
    (406.0, 406.1, "COSPAS-SARSAT distress beacons"), (420.0, 450.0, "amateur 70 cm"),
    (433.05, 434.79, "ISM 433: remotes, sensors, LPD radios"), (446.0, 446.2, "PMR446 walkie-talkies"),
    (450.0, 470.0, "land mobile / UHF business"), (470.0, 790.0, "digital TV (DVB-T/ATSC)"),
    (791.0, 821.0, "LTE 800 downlink"), (832.0, 862.0, "LTE 800 uplink"),
    (863.0, 870.0, "ISM 868: LoRa, alarms, smart home"), (902.0, 928.0, "ISM 915 (Americas): LoRa, meters"),
    (880.0, 915.0, "GSM/LTE 900 uplink"), (925.0, 960.0, "GSM/LTE 900 downlink"),
    (1087.0, 1093.0, "ADS-B aircraft (1090)"), (1215.0, 1300.0, "amateur 23 cm / GNSS L2"),
    (1525.0, 1559.0, "Inmarsat L-band"), (1559.0, 1610.0, "GNSS L1 (GPS/GLONASS/Galileo)"),
]

# ---------------------------------------------------------------- helpers (pure, testable)


def band_of(mhz: float) -> str:
    """Known allocations for a frequency, most specific first (regions differ, so all are listed)."""
    hits = sorted((b for b in BANDS if b[0] <= mhz <= b[1]), key=lambda b: b[1] - b[0])
    return " | ".join(b[2] for b in hits) if hits else "unknown"


def parse_rtl_power(text: str):
    """Parse rtl_power CSV into a list of sweeps: (timestamp, freqs_hz, power_db).
    A new sweep starts whenever the hop frequency wraps around."""
    groups, prev_lo = [], None
    for r in csv.reader(io.StringIO(text)):
        if len(r) < 7:
            continue
        lo, step = float(r[2]), float(r[4])
        if prev_lo is None or lo <= prev_lo:
            groups.append(((r[0] + r[1]).strip(), []))
        prev_lo = lo
        vals = [float(x) for x in r[6:] if x.strip() not in ("", "nan", "-nan")]
        groups[-1][1].extend((lo + i * step, v) for i, v in enumerate(vals))
    sweeps = []
    for key, pts in groups:
        if pts:
            arr = np.array(sorted(pts))
            sweeps.append((key, arr[:, 0], arr[:, 1]))
    if len(sweeps) > 1 and len(sweeps[-1][1]) < 0.9 * len(sweeps[0][1]):
        sweeps.pop()  # incomplete last sweep
    return sweeps


def noise_floor(p: np.ndarray) -> np.ndarray:
    """Rolling median noise floor."""
    w = max(30, len(p) // 40)
    return np.array([np.median(p[max(0, i - w): i + w]) for i in range(len(p))])


def find_peaks(f: np.ndarray, p: np.ndarray, thresh_db: float = 7, max_n: int = 30):
    """Group contiguous bins above the local noise floor into signals."""
    floor = noise_floor(p)
    ex = p - floor
    hot = ex > thresh_db
    out, i = [], 0
    while i < len(f):
        if hot[i]:
            j = i
            while j + 1 < len(f) and hot[j + 1]:
                j += 1
            k = i + int(np.argmax(ex[i:j + 1]))
            out.append({"peak_mhz": round(f[k] / 1e6, 4), "from_mhz": round(f[i] / 1e6, 4),
                        "to_mhz": round(f[j] / 1e6, 4), "snr_db": round(float(ex[k]), 1),
                        "band": band_of(f[k] / 1e6)})
            i = j + 1
        else:
            i += 1
    out.sort(key=lambda x: -x["snr_db"])
    return out[:max_n], floor


# UHF television channels in the European 8 MHz raster (channel 21 starts at 470 MHz).
UHF_TV_CHANNELS = [(n, 470.0 + 8.0 * (n - 21), 470.0 + 8.0 * (n - 21) + 8.0) for n in range(21, 61)]


def slow_floor(p_db: np.ndarray, blocks: int = 16) -> np.ndarray:
    """Smooth noise floor that ignores wideband signals: 25th percentile per block, interpolated across bins."""
    n = len(p_db)
    if n < 8:
        return np.full(n, float(np.percentile(p_db, 25)))
    edges = np.linspace(0, n, blocks + 1).astype(int)
    centers, vals = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        centers.append((a + b - 1) / 2.0)
        vals.append(float(np.percentile(p_db[a:b], 25)))
    return np.interp(np.arange(n), centers, vals)


def scan_tv_channels(f: np.ndarray, p: np.ndarray, threshold_db: float = 8.0):
    """Group a UHF spectrum into 8 MHz TV channels and flag active ones with an analog/wideband hint.

    Analog PAL B/G puts a narrow vision carrier at lower edge + 1.25 MHz and the FM sound carrier
    5.5 MHz above it; digital TV fills the 8 MHz channel more evenly. The hint is heuristic and
    depends on the rtl_power bin size; confirm a candidate with waterfall/listen."""
    floor = slow_floor(p)
    ex = p - floor
    out = []
    for ch, lo, hi in UHF_TV_CHANNELS:
        m = (f >= lo * 1e6) & (f < hi * 1e6)
        if not m.any():
            continue
        cf, ce = f[m], ex[m]
        peak_i = int(np.argmax(ce))
        peak_snr = float(ce[peak_i])
        if peak_snr < threshold_db:
            continue
        vision, sound = lo + 1.25, lo + 6.75

        def near(freq_mhz):
            mm = np.abs(cf / 1e6 - freq_mhz) <= 0.16
            return float(ce[mm].max()) if mm.any() else None

        v_snr, s_snr = near(vision), near(sound)
        med = float(np.median(ce))
        if v_snr is not None and v_snr >= threshold_db and v_snr >= peak_snr - 3 and v_snr - med >= 6:
            hint = f"analog TV (vision carrier near {vision:g} MHz)"
        elif med >= threshold_db * 0.5 and peak_snr - med < 8:
            hint = "wideband (digital TV or other)"
        else:
            hint = "unclassified"
        out.append({
            "channel": ch,
            "range_mhz": [lo, hi],
            "vision_mhz": vision,
            "sound_mhz": sound,
            "strongest_mhz": round(float(cf[peak_i] / 1e6), 4),
            "peak_snr_db": round(peak_snr, 1),
            "vision_snr_db": round(v_snr, 1) if v_snr is not None else None,
            "sound_snr_db": round(s_snr, 1) if s_snr is not None else None,
            "median_snr_db": round(med, 1),
            "hint": hint,
        })
    out.sort(key=lambda c: -c["peak_snr_db"])
    return out, floor


def spectral_peaks(freqs: np.ndarray, avg_db: np.ndarray, noise_db: float, center_hz: float,
                   min_snr_db: float = 6.0, max_n: int = 12):
    """Strongest narrow lines in an averaged spectrum; peaks must be local maxima and are spaced >= 3 bins."""
    ex = avg_db - noise_db
    if len(ex) < 3:
        return []
    cand = np.where((ex[1:-1] > ex[:-2]) & (ex[1:-1] >= ex[2:]) & (ex[1:-1] >= min_snr_db))[0] + 1
    cand = cand[np.argsort(ex[cand])[::-1]]
    picked: list[int] = []
    for i in cand:
        if all(abs(int(i) - j) > 2 for j in picked):
            picked.append(int(i))
        if len(picked) >= max_n:
            break
    return [{"offset_khz": round((freqs[i] - center_hz) / 1e3, 2),
             "freq_mhz": round(freqs[i] / 1e6, 6),
             "snr_db": round(float(ex[i]), 1),
             "band": band_of(freqs[i] / 1e6)} for i in picked]


def analyze_iq(iq: np.ndarray, fs: float, tune_hz: float, center_hz: float, span_hz: float, rows: int = 300):
    """Spectrogram of complex IQ cropped to [center-span/2, center+span/2] plus signal statistics."""
    nfft = 1 << int(np.ceil(np.log2(fs / (span_hz / 400))))
    nfft = min(max(nfft, 256), 65536)
    frames = len(iq) // nfft
    if frames < 2:
        raise ValueError("not enough samples for a spectrogram")
    x = iq[: frames * nfft].reshape(frames, nfft) * np.hanning(nfft)
    S = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2
    freqs = tune_hz + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    sel = (freqs >= center_hz - span_hz / 2) & (freqs <= center_hz + span_hz / 2)
    S, freqs = S[:, sel], freqs[sel]
    k = max(1, frames // rows)  # frames averaged per displayed row
    rows = frames // k
    S = S[: rows * k].reshape(rows, k, -1).mean(axis=1)
    db = 10 * np.log10(S + 1e-12)
    noise = float(np.median(db))
    avg = db.mean(axis=0)
    peaks = spectral_peaks(freqs, avg, noise, center_hz)
    peak_i = int(np.argmax(avg))
    peak_snr = float(avg[peak_i] - noise)
    lin = np.clip(10 ** ((avg - noise) / 10) - 1, 0, None)
    occ = None
    if lin.sum() > 0 and peak_snr > 3:
        c = np.cumsum(lin) / lin.sum()
        lo = freqs[np.searchsorted(c, 0.005)]
        hi = freqs[min(np.searchsorted(c, 0.995), len(freqs) - 1)]
        occ = round((hi - lo) / 1e3, 1)
    chan = db[:, max(0, peak_i - 3): peak_i + 4].mean(axis=1)
    active = chan > noise + 6
    duration = rows * k * nfft / fs
    stats = {
        "duration_s": round(duration, 2),
        "resolution_hz": round(fs / nfft, 1),
        "strongest_offset_khz": round((freqs[peak_i] - center_hz) / 1e3, 2),
        "strongest_snr_db_avg": round(peak_snr, 1),
        "occupied_bw_khz_99pct": occ,
        "active_time_fraction": round(float(active.mean()), 2),
        "bursts_count": int(np.sum(np.diff(active.astype(int)) == 1)) + int(active[0]),
        "peaks": peaks,
    }
    return db, freqs, noise, stats


def activity_channels(f: np.ndarray, M: np.ndarray, times: list[str], thresh_db: float):
    """Per-channel activity from a (sweeps x bins) matrix of power."""
    base = float(np.median(M))
    ex = M - base
    act = ex > thresh_db
    frac = act.mean(axis=0)
    chans, i, n = [], 0, len(f)
    while i < n:
        if frac[i] > 0:
            j = i
            while j + 1 < n and frac[j + 1] > 0:
                j += 1
            k = i + int(np.argmax(ex[:, i:j + 1].max(axis=0)))
            seen = [times[t] for t in range(len(times)) if act[t, k]]
            chans.append({"freq_mhz": round(f[k] / 1e6, 4), "band": band_of(f[k] / 1e6),
                          "active_fraction": round(float(frac[k]), 2), "max_snr_db": round(float(ex[:, k].max()), 1),
                          "kind": "continuous" if frac[k] > 0.9 else "intermittent",
                          "first_seen": seen[0] if seen else None, "last_seen": seen[-1] if seen else None})
            i = j + 1
        else:
            i += 1
    chans.sort(key=lambda c: (c["kind"] != "intermittent", -c["max_snr_db"]))
    return chans, ex


def write_wav(path: Path, audio: np.ndarray, rate: int, out_rate: int = 16000):
    """Write int16 mono audio, decimating by an integer factor to out_rate."""
    factor = max(1, rate // out_rate)
    if factor > 1:
        n = len(audio) // factor * factor
        audio = audio[:n].reshape(-1, factor).mean(axis=1)
    a = np.clip(audio, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate // factor)
        w.writeframes(a.tobytes())
    return a.astype(np.float32), rate // factor


# ---------------------------------------------------------------- hardware layer


def tool_path(name: str) -> str:
    p = shutil.which(name)
    if not p:
        hints = {"rtl_433": "brew install rtl_433 / apt install rtl-433",
                 "whisper-cli": "brew install whisper-cpp (or build whisper.cpp)"}
        raise RuntimeError(f"`{name}` not found in PATH. Install: "
                           + hints.get(name, "brew install librtlsdr / apt install rtl-sdr"))
    return p


def whisper_bin() -> str | None:
    """Resolve the whisper.cpp CLI, preferring the explicit WHISPER_CLI override."""
    w = WHISPER_CLI or shutil.which("whisper-cli")
    if not w:
        return None
    return w if Path(w).exists() else shutil.which(w)


def ppm_args() -> list[str]:
    """Frequency correction passed to librtlsdr tools (omitted when zero)."""
    return ["-p", f"{PPM:g}"] if PPM else []


_HW: dict | None = None


def hardware() -> dict:
    """Detect tuner and gain table once via `rtl_test -t`."""
    global _HW
    if _HW is not None:
        return _HW
    hw = {"tuner": "unknown", "gains": [], "range_mhz": [24, 1766]}
    try:
        r = subprocess.run([tool_path("rtl_test"), "-d", DEVICE, "-t"], capture_output=True, text=True, timeout=15)
        out = r.stdout + r.stderr
        m = re.search(r"Found (.+?) tuner", out)
        if m:
            hw["tuner"] = m.group(1).strip()
        m = re.search(r"Supported gain values \(\d+\):([\d.\s-]+)", out)
        if m:
            hw["gains"] = [float(x) for x in m.group(1).split()]
        m = re.search(r"Using device \d+: (.+)", out)
        hw["device"] = m.group(1).strip() if m else None
        if "No supported devices found" in out or "No matching devices" in out:
            hw["error"] = "no RTL-SDR device found"
        elif not hw.get("device"):
            hw["error"] = "RTL-SDR device not accessible (unplugged or busy)"
    except Exception as e:  # pragma: no cover - hardware dependent
        hw["error"] = str(e)
    for key, rng in TUNER_RANGES.items():
        if key.lower() in hw["tuner"].lower().replace(" ", ""):
            hw["range_mhz"] = list(rng)
    gain_env = os.environ.get("SDR_GAIN")
    hw["gain"] = float(gain_env) if gain_env else (max(hw["gains"]) if hw["gains"] else 40.0)
    if not hw.get("error"):
        _HW = hw
    return hw


def gain() -> str:
    return str(hardware()["gain"])


def check_freq(*mhz: float):
    hw = hardware()
    if hw.get("error"):
        raise RuntimeError(hw["error"])
    lo, hi = hw["range_mhz"]
    for f in mhz:
        if not lo <= f <= hi:
            raise ValueError(f"{f} MHz is outside this tuner's range ({lo}-{hi} MHz)")


def run_for(cmd, seconds, stdout=None):
    p = subprocess.Popen(cmd, stdout=stdout or subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    time.sleep(0.3)


def rtl_power(start, stop, bin_hz, integ, total=None):
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, dir=DATA) as tf:
        path = tf.name
    cmd = [tool_path("rtl_power"), "-d", DEVICE, "-f", f"{start}M:{stop}M:{int(bin_hz)}", "-g", gain(),
           *ppm_args(), "-i", str(integ)]
    cmd += ["-e", f"{int(total)}s"] if total else ["-1"]
    try:
        subprocess.run(cmd + [path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=(total or 0) + 240)
        return parse_rtl_power(Path(path).read_text())
    finally:
        os.unlink(path)


def capture_iq(center_hz, fs, seconds):
    tune = center_hz - fs / 4  # keep the DC spike away from the signal of interest
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".u8", delete=False, dir=DATA) as tf:
        path = tf.name
    try:
        subprocess.run([tool_path("rtl_sdr"), "-d", DEVICE, "-f", str(int(tune)), "-s", str(int(fs)), "-g", gain(),
                        *ppm_args(), "-n", str(int(fs * seconds)), path],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=seconds + 30)
        raw = np.fromfile(path, dtype=np.uint8).astype(np.float32)
    finally:
        os.unlink(path)
    return (raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5), tune


# ---------------------------------------------------------------- plotting


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _dark(fig, ax):
    fig.patch.set_facecolor("#0e1116")
    ax.set_facecolor("#0e1116")
    ax.tick_params(colors="#aab", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#333")
    ax.xaxis.label.set_color("#aab")
    ax.yaxis.label.set_color("#aab")
    ax.title.set_color("#dde")


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    _plt().close(fig)
    return buf.getvalue()


def plot_spectrum(f, p, floor, peaks, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
    _dark(fig, ax)
    ax.plot(f / 1e6, p, color="#5ad1ff", lw=0.7)
    ax.plot(f / 1e6, floor, color="#555", lw=0.6, ls="--")
    for pk in peaks[:12]:
        y = p[np.argmin(abs(f / 1e6 - pk["peak_mhz"]))]
        ax.annotate(f"{pk['peak_mhz']:.3f}", (pk["peak_mhz"], y), color="#ffd166", fontsize=7, ha="center",
                    xytext=(0, 6), textcoords="offset points")
    ax.set_xlabel("MHz")
    ax.set_ylabel("dB")
    ax.set_title(title)
    ax.grid(color="#222", lw=0.5)
    fig.tight_layout()
    return _png(fig)


def plot_tv_scan(f, p, floor, channels, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 4.5), dpi=100)
    _dark(fig, ax)
    ax.plot(f / 1e6, p, color="#5ad1ff", lw=0.7)
    ax.plot(f / 1e6, floor, color="#555", lw=0.6, ls="--")
    for ch in channels:
        lo, hi = ch["range_mhz"]
        ax.axvspan(lo, hi, color="#ffd166", alpha=0.10)
        y = p[np.argmin(abs(f / 1e6 - ch["strongest_mhz"]))]
        ax.annotate(f"ch{ch['channel']} {ch['strongest_mhz']:.3f}", (ch["strongest_mhz"], y), color="#ffd166",
                    fontsize=7, ha="center", xytext=(0, 6), textcoords="offset points")
    ax.set_xlabel("MHz")
    ax.set_ylabel("dB")
    ax.set_title(title)
    ax.grid(color="#222", lw=0.5)
    fig.tight_layout()
    return _png(fig)


def plot_waterfall(db, freqs, noise, center_hz, duration, peak_snr, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 6), dpi=100)
    _dark(fig, ax)
    ax.imshow(db, aspect="auto", cmap="inferno", vmin=noise - 3, vmax=noise + max(25, peak_snr),
              extent=[(freqs[0] - center_hz) / 1e3, (freqs[-1] - center_hz) / 1e3, duration, 0])
    ax.set_xlabel(f"offset from {center_hz / 1e6:g} MHz, kHz")
    ax.set_ylabel("time, s")
    ax.set_title(title)
    fig.tight_layout()
    return _png(fig)


def plot_audio(a, rate, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=100)
    _dark(fig, ax)
    ax.specgram(a, NFFT=512, Fs=rate, noverlap=256, cmap="magma")
    ax.set_ylim(0, rate / 2)
    ax.set_xlabel("time, s")
    ax.set_ylabel("Hz")
    ax.set_title(title)
    fig.tight_layout()
    return _png(fig)


def plot_activity(ex, f, n_sweeps, thresh_db, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    _dark(fig, ax)
    ax.imshow(ex, aspect="auto", cmap="viridis", vmin=0, vmax=max(20, thresh_db * 2),
              extent=[f[0] / 1e6, f[-1] / 1e6, n_sweeps, 0])
    ax.set_xlabel("MHz")
    ax.set_ylabel("sweep # (~5 s each)")
    ax.set_title(title)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- Pure-NumPy IQ demodulation

def load_cu8(path: Path, max_bytes: int = 200 * 1024 * 1024) -> np.ndarray:
    """Load interleaved unsigned 8-bit IQ (.cu8) as normalized complex64 samples."""
    if not path.is_file():
        raise FileNotFoundError(f"IQ file not found: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"IQ file exceeds {max_bytes // (1024 * 1024)} MiB safety limit: {path} ({size} bytes)")
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size < 2:
        raise ValueError(f"IQ file is empty or too short: {path}")
    raw = raw[: (raw.size // 2) * 2].astype(np.float32) - 127.5
    return ((raw[0::2] + 1j * raw[1::2]) / 127.5).astype(np.complex64)


def _fir_lowpass(cutoff_hz: float, fs: float, numtaps: int = 63) -> np.ndarray:
    fc = float(np.clip(cutoff_hz / fs, 1e-4, 0.48))
    n = np.arange(numtaps, dtype=np.float64) - (numtaps - 1) / 2.0
    h = np.sinc(2.0 * fc * n) * np.hanning(numtaps)
    s = float(np.sum(h))
    return (h / (s if abs(s) > 1e-12 else 1.0)).astype(np.float32)


def _lowpass_decimate(z: np.ndarray, fs: float, target_fs: float, cutoff_hz: float) -> tuple[np.ndarray, float]:
    """Filter with a Hann-sinc FIR and decimate in up to two stages for speed."""
    cur = np.asarray(z, dtype=np.complex64 if np.iscomplexobj(z) else np.float32)
    cur_fs = float(fs)
    total_dec = max(1, int(round(cur_fs / max(1.0, target_fs))))
    if total_dec <= 1:
        h = _fir_lowpass(cutoff_hz, cur_fs, numtaps=63)
        return np.convolve(cur, h, mode="same"), cur_fs

    stages: list[int] = []
    if total_dec > 20:
        s1 = int(np.sqrt(total_dec))
        s1 = max(2, min(s1, total_dec))
        s2 = max(1, total_dec // s1)
        stages = [s1, s2] if s2 > 1 else [s1]
    else:
        stages = [total_dec]

    for idx, d in enumerate(stages):
        is_last = idx == len(stages) - 1
        nyq_cut = 0.40 * (cur_fs / d)
        cut = min(cutoff_hz, nyq_cut) if is_last else nyq_cut
        h = _fir_lowpass(cut, cur_fs, numtaps=63 if cur.size >= 128 else max(15, (cur.size // 4) | 1))
        cur = np.convolve(cur, h, mode="same")[::d]
        cur_fs /= d
    return cur, cur_fs


def _resample_linear(x: np.ndarray, in_fs: float, out_fs: float) -> np.ndarray:
    if abs(in_fs - out_fs) < 1.0 or x.size < 2:
        return x
    n_out = max(1, int(round(x.size * out_fs / in_fs)))
    t_in = np.linspace(0.0, 1.0, x.size, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(t_out, t_in, x).astype(np.float32)


def demodulate_iq_analog(
    iq: np.ndarray,
    fs: float,
    offset_hz: float = 0.0,
    mode: str = "nfm",
    bw_hz: float = 0.0,
    audio_rate: int = 16000,
) -> tuple[np.ndarray, int, dict]:
    """Pure-NumPy analog demodulator for complex IQ: wfm, nfm, am, usb, lsb, cw."""
    mode = mode.lower().strip()
    valid = ("wfm", "nfm", "am", "usb", "lsb", "cw")
    if mode not in valid:
        raise ValueError(f"mode must be one of {list(valid)}")

    if fs <= 0:
        raise ValueError("fs must be > 0")
    z = np.asarray(iq, dtype=np.complex64)
    if z.size < 2:
        raise ValueError("Not enough IQ samples for analog demodulation.")
    if mode not in ("cw", "am"):
        z = z - np.mean(z)  # remove DC spike (skip for CW/AM where carrier may sit at 0 Hz)
    if abs(offset_hz) > 0.5:
        n = np.arange(z.size, dtype=np.float64)
        z = (z * np.exp(-2j * np.pi * offset_hz * n / fs)).astype(np.complex64)

    defaults = {
        "wfm": (180e3, 240e3),
        "nfm": (12.5e3, 48e3),
        "am": (10e3, 48e3),
        "usb": (2.7e3, 16e3),
        "lsb": (2.7e3, 16e3),
        "cw": (0.8e3, 16e3),
    }
    def_bw, ch_target_fs = defaults[mode]
    eff_bw = float(bw_hz) if bw_hz and bw_hz > 0 else def_bw

    if mode in ("wfm", "nfm", "am"):
        z_ch, ch_fs = _lowpass_decimate(z, fs, ch_target_fs, cutoff_hz=eff_bw * 0.55)
        if mode in ("wfm", "nfm"):
            if z_ch.size < 2:
                audio_raw = np.zeros(1, dtype=np.float32)
            else:
                audio_raw = np.angle(z_ch[1:] * np.conj(z_ch[:-1])).astype(np.float32)
                if mode == "wfm":
                    # Vectorized 50 us single-pole FM de-emphasis FIR approximation
                    dt_s = 1.0 / ch_fs
                    alpha = float(dt_s / (50e-6 + dt_s))
                    n_taps = max(8, min(512, int(round(8.0 * 50e-6 * ch_fs))))
                    k = np.arange(n_taps, dtype=np.float64)
                    h_de = alpha * ((1.0 - alpha) ** k)
                    h_de = (h_de / np.sum(h_de)).astype(np.float32)
                    audio_raw = np.convolve(audio_raw, h_de, mode="full")[:audio_raw.size]
        else:
            env = np.abs(z_ch).astype(np.float32)
            audio_raw = env - float(np.mean(env))
        audio_raw = audio_raw - float(np.mean(audio_raw))
        audio_lp, lp_fs = _lowpass_decimate(audio_raw, ch_fs, audio_rate, cutoff_hz=min(audio_rate * 0.44, 7000.0))
        audio = _resample_linear(np.real(audio_lp).astype(np.float32), lp_fs, audio_rate)
    elif mode in ("usb", "lsb"):
        half_bw = eff_bw * 0.5
        z_ch, ch_fs = _lowpass_decimate(z, fs, max(ch_target_fs, eff_bw * 4.0), cutoff_hz=eff_bw * 1.1)
        n = np.arange(z_ch.size, dtype=np.float64)
        shift_dir = -1.0 if mode == "usb" else 1.0
        # Shift target sideband to 0 Hz, low-pass to +/- half_bw, then shift back to audio baseband
        z_bb = z_ch * np.exp(shift_dir * 2j * np.pi * half_bw * n / ch_fs)
        h_sb = _fir_lowpass(half_bw, ch_fs, numtaps=63 if z_bb.size >= 128 else max(15, (z_bb.size // 4) | 1))
        z_sb = np.convolve(z_bb, h_sb, mode="same")
        z_audio = z_sb * np.exp(-shift_dir * 2j * np.pi * half_bw * n / ch_fs)
        audio_raw = np.real(z_audio).astype(np.float32)
        audio = _resample_linear(audio_raw, ch_fs, audio_rate)
    else:  # cw
        bfo_hz = 700.0
        z_ch, ch_fs = _lowpass_decimate(z, fs, ch_target_fs, cutoff_hz=max(200.0, eff_bw * 0.6))
        n = np.arange(z_ch.size, dtype=np.float64)
        audio_raw = np.real(z_ch * np.exp(2j * np.pi * bfo_hz * n / ch_fs)).astype(np.float32)
        audio = _resample_linear(audio_raw, ch_fs, audio_rate)

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-8:
        audio = audio * (24000.0 / peak)
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    meta = {
        "mode": mode,
        "offset_khz": round(offset_hz / 1e3, 2),
        "bw_khz": round(eff_bw / 1e3, 2),
        "audio_rate_hz": audio_rate,
        "duration_s": round(audio.size / float(audio_rate), 2),
        "audio_rms": round(rms, 1),
    }
    return audio.astype(np.float32), audio_rate, meta


def _estimate_bit_period_samples(bits: np.ndarray, ch_fs: float) -> float:
    """Estimate the fundamental bit/symbol period in samples from run-lengths."""
    if bits.size < 4:
        return max(1.0, ch_fs / 1000.0)
    changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    bounds = np.concatenate(([0], changes, [bits.size]))
    runs = np.diff(bounds)
    # Drop leading/trailing idle segments and tiny glitch runs (< 35 us)
    min_run = max(2, int(round(ch_fs * 35e-6)))
    interior = runs[1:-1] if runs.size > 2 else runs
    valid = interior[interior >= min_run]
    if valid.size == 0:
        valid = runs[runs >= 2]
    if valid.size == 0:
        return max(1.0, ch_fs / 1000.0)
    # Cluster around the shortest reliable pulse (p15..p30)
    short_ref = float(np.percentile(valid, 20))
    cluster = valid[(valid >= short_ref * 0.65) & (valid <= short_ref * 1.45)]
    return float(np.median(cluster)) if cluster.size else short_ref


def demodulate_iq_digital(
    iq: np.ndarray,
    fs: float,
    offset_hz: float = 0.0,
    mode: str = "auto",
    bw_hz: float = 50e3,
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    """Extract raw 0/1 bits, pulse widths (us), baud rate, and bursts from OOK/ASK or 2-FSK IQ."""
    mode = mode.lower().strip()
    if mode not in ("auto", "ook", "fsk"):
        raise ValueError("mode must be one of auto, ook, fsk")

    if fs <= 0:
        raise ValueError("fs must be > 0")
    z = np.asarray(iq, dtype=np.complex64)
    if z.size < 32:
        raise ValueError("Not enough IQ samples for digital demodulation.")
    z = z - np.mean(z)
    if abs(offset_hz) > 0.5:
        n = np.arange(z.size, dtype=np.float64)
        z = (z * np.exp(-2j * np.pi * offset_hz * n / fs)).astype(np.complex64)

    eff_bw = float(np.clip(bw_hz, 8e3, 400e3))
    target_fs = float(np.clip(eff_bw * 2.2, 64e3, 160e3))
    z_ch, ch_fs = _lowpass_decimate(z, fs, target_fs, cutoff_hz=eff_bw * 0.55)
    if z_ch.size < 32:
        raise ValueError("Not enough IQ samples after filtering for digital demodulation.")

    env = np.abs(z_ch).astype(np.float32)
    # Smooth envelope lightly (~30 us)
    sm_len = max(3, min(15, int(round(ch_fs * 30e-6)) | 1))
    env_sm = np.convolve(env, np.ones(sm_len, dtype=np.float32) / sm_len, mode="same")

    # Rayleigh complex Gaussian noise has raw CV ~0.52; a constant-envelope carrier has raw CV < 0.32
    raw_cv = float(np.std(env) / max(1e-6, float(np.mean(env))))
    env_low = float(np.percentile(env_sm, 20))
    env_med = float(np.median(env_sm))
    noise_ref = min(env_med, env_low * 1.25)
    # ~200 us block-averaged envelope + 0.8 ms order statistic catches ultra-sparse OOK frames
    # regardless of capture length while ignoring isolated sub-ms EMI/startup clicks
    blk_len = max(5, min(63, int(round(ch_fs * 200e-6)) | 1))
    env_blk = np.convolve(env, np.ones(blk_len, dtype=np.float32) / blk_len, mode="same")
    k_on = min(max(12, int(round(ch_fs * 0.0008))), max(1, env_blk.size // 4))
    env_peak = float(np.partition(env_blk, env_blk.size - k_on)[-k_on])
    burst_snr_db = float(20.0 * np.log10(max(env_peak, 1e-6) / max(noise_ref, 1e-6)))

    sig_thresh = max(noise_ref * 2.5, noise_ref + 0.30 * (env_peak - noise_ref))
    is_continuous_carrier = (raw_cv < 0.32) and (env_med > 1e-4)
    has_burst_signal = (burst_snr_db >= 10.0) and (env_peak > 1e-4) and (int(np.sum(env_sm > sig_thresh)) >= k_on)
    if not is_continuous_carrier and not has_burst_signal:
        stats = {
            "signal_detected": False,
            "mode_detected": "none",
            "snr_db": round(burst_snr_db, 1),
            "offset_khz": round(offset_hz / 1e3, 2),
            "bw_khz": round(eff_bw / 1e3, 1),
            "channel_rate_khz": round(ch_fs / 1e3, 1),
            "duration_ms": round((z_ch.size / ch_fs) * 1e3, 1),
            "bit_period_us": None,
            "baud_rate": None,
            "fsk_deviation_khz": None,
            "unit": "amplitude",
            "pulse_widths_us_sample": [],
            "bursts_count": 0,
            "bursts": [],
            "note": "No digital OOK/FSK signal detected above noise floor.",
        }
        return stats, env_sm, np.zeros(env_sm.size, dtype=np.uint8), ch_fs

    if is_continuous_carrier:
        active_mask = np.ones(env_sm.shape, dtype=bool)
        env_hi_sig = env_med
    else:
        sig_pts = env_sm[env_sm > sig_thresh]
        env_hi_sig = float(np.percentile(sig_pts, 70)) if sig_pts.size >= 8 else env_peak
        active_mask = env_sm > max(noise_ref * 2.5, noise_ref + 0.35 * (env_hi_sig - noise_ref))
    env_thresh = 0.5 * (noise_ref + env_hi_sig)

    inst_f = np.angle(z_ch[1:] * np.conj(z_ch[:-1])).astype(np.float32) * float(ch_fs / (2.0 * np.pi))
    inst_f = np.concatenate(([inst_f[0]], inst_f))
    inst_f_sm = np.convolve(inst_f, np.ones(sm_len, dtype=np.float32) / sm_len, mode="same")

    # Auto-classify OOK vs 2-FSK
    chosen = mode
    fsk_dev_khz = 0.0
    if chosen == "auto":
        if np.sum(active_mask) >= 32:
            env_act_raw = env[active_mask]
            raw_cv_active = float(np.std(env_act_raw) / max(1e-6, float(np.mean(env_act_raw))))
            f_active = inst_f_sm[active_mask]
            f_spread = float(np.percentile(f_active, 90) - np.percentile(f_active, 10)) / 2.0
            if f_spread >= 1500.0 and raw_cv_active < 0.32 and (is_continuous_carrier or float(np.mean(active_mask)) > 0.01):
                chosen = "fsk"
            else:
                chosen = "ook"
        else:
            chosen = "ook"

    if chosen == "ook":
        trace = env_sm
        bits = (env_sm >= env_thresh).astype(np.uint8)
        unit_label = "amplitude"
    else:
        trace = inst_f_sm / 1e3  # kHz
        f_ref = inst_f_sm[active_mask] if np.sum(active_mask) >= 16 else inst_f_sm
        f_lo = float(np.percentile(f_ref, 10))
        f_hi = float(np.percentile(f_ref, 90))
        f_mid = 0.5 * (f_lo + f_hi)
        fsk_dev_khz = round(abs(f_hi - f_lo) / 2000.0, 2)
        bits = ((inst_f_sm >= f_mid) & active_mask).astype(np.uint8)
        # If the whole capture is active constant-envelope FSK, ignore strict active_mask clipping
        if float(np.mean(active_mask)) > 0.75:
            bits = (inst_f_sm >= f_mid).astype(np.uint8)
        unit_label = "kHz"

    # Estimate bit period and baud rate
    if chosen == "fsk":
        f_changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
        bit_samps = _estimate_bit_period_samples(bits, ch_fs) if f_changes.size >= 2 else max(1.0, ch_fs / 1000.0)
    else:
        bit_samps = _estimate_bit_period_samples(bits, ch_fs)
    bit_us = (bit_samps / ch_fs) * 1e6
    baud = round(1e6 / max(1.0, bit_us), 1)

    # Burst slicing: group regions separated by > 6 bit periods of silence
    bursts_out: list[dict] = []
    if chosen == "ook":
        gap_samps = max(8, int(round(bit_samps * 6.0)))
        on_idx = np.flatnonzero(bits > 0)
        segments: list[tuple[int, int]] = []
        if on_idx.size:
            s0 = int(on_idx[0])
            prev = s0
            for idx in on_idx[1:]:
                ii = int(idx)
                if ii - prev > gap_samps:
                    segments.append((s0, prev + 1))
                    s0 = ii
                prev = ii
            segments.append((s0, prev + 1))
    else:
        gap_samps = max(8, int(round(bit_samps * 6.0)))
        on_idx = np.flatnonzero(active_mask)
        segments = []
        if on_idx.size:
            s0 = int(on_idx[0])
            prev = s0
            for idx in on_idx[1:]:
                ii = int(idx)
                if ii - prev > gap_samps:
                    segments.append((s0, prev + 1))
                    s0 = ii
                prev = ii
            segments.append((s0, prev + 1))

    max_bits = 2048
    for s0, s1 in segments[:10]:
        seg_len = s1 - s0
        n_bits = int(round(seg_len / max(1.0, bit_samps)))
        if n_bits < 2:
            continue
        take_bits = min(n_bits, max_bits)
        truncated = n_bits > max_bits
        sampled: list[str] = []
        for b in range(take_bits):
            b0 = s0 + int(round(b * bit_samps))
            b1 = min(s1, s0 + int(round((b + 1) * bit_samps)))
            if b1 <= b0:
                continue
            sampled.append("1" if float(np.mean(bits[b0:b1])) >= 0.5 else "0")
        bit_str = "".join(sampled)
        pad_len = ((len(bit_str) + 3) // 4) * 4
        hex_str = hex(int(bit_str.ljust(pad_len, "0"), 2))[2:].upper().zfill(pad_len // 4) if bit_str else ""
        bursts_out.append({
            "start_ms": round((s0 / ch_fs) * 1e3, 2),
            "duration_ms": round((seg_len / ch_fs) * 1e3, 2),
            "bit_count": len(bit_str),
            "total_bits": n_bits,
            "truncated": truncated,
            "bits": bit_str,
            "hex": hex_str,
        })

    # Pulse width histogram summary (us)
    changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    bounds = np.concatenate(([0], changes, [bits.size]))
    runs = np.diff(bounds)
    min_run = max(2, int(round(ch_fs * 35e-6)))
    run_us = [round(float(r / ch_fs * 1e6), 1) for r in runs if r >= min_run][:24]

    stats = {
        "signal_detected": True,
        "mode_detected": chosen,
        "snr_db": round(burst_snr_db, 1),
        "offset_khz": round(offset_hz / 1e3, 2),
        "bw_khz": round(eff_bw / 1e3, 1),
        "channel_rate_khz": round(ch_fs / 1e3, 1),
        "duration_ms": round((z_ch.size / ch_fs) * 1e3, 1),
        "bit_period_us": round(bit_us, 1),
        "baud_rate": baud,
        "fsk_deviation_khz": fsk_dev_khz if chosen == "fsk" else None,
        "unit": unit_label,
        "pulse_widths_us_sample": run_us,
        "bursts_count": len(bursts_out),
        "bursts": bursts_out,
    }
    return stats, trace, bits, ch_fs


def plot_digital_demod(baseband: np.ndarray, bits_wave: np.ndarray, ch_fs: float, mode: str, title: str) -> bytes:
    plt = _plt()
    # Zoom onto at most 60 ms around the start of activity for crisp visual inspection
    on_idx = np.flatnonzero(bits_wave > 0)
    if on_idx.size:
        s0 = max(0, int(on_idx[0]) - int(ch_fs * 0.002))
        s1 = min(baseband.size, s0 + int(ch_fs * 0.06))
    else:
        s0, s1 = 0, min(baseband.size, int(ch_fs * 0.06))
    t_ms = (np.arange(s1 - s0) + s0) / ch_fs * 1e3
    bb_seg = baseband[s0:s1]
    bit_seg = bits_wave[s0:s1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.4), dpi=100, sharex=True)
    _dark(fig, ax1)
    _dark(fig, ax2)
    ax1.plot(t_ms, bb_seg, color="#38bdf8", lw=0.9)
    ax1.set_ylabel("Freq (kHz)" if mode == "fsk" else "Envelope")
    ax1.set_title(title)
    ax2.step(t_ms, bit_seg, where="post", color="#34d399", lw=1.2)
    ax2.set_ylim(-0.15, 1.15)
    ax2.set_yticks([0, 1])
    ax2.set_ylabel("Bit (0 / 1)")
    ax2.set_xlabel("time, ms")
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- MCP server

INSTRUCTIONS = """You control a real RTL-SDR radio receiver (receive only). Ask the user to confirm that the
dongle is plugged in and that you may use the radio before the first capture or scan in a session; the dongle
may be unplugged between uses. Call sdr_info first to learn the tuner, its frequency range and gain.
Only one tool can use the radio at a time, calls are serialized.
The configured PPM correction is applied to every tune, so reported frequencies are accurate.
A good workflow: survey (scan_band for TV/FM channel tables, spectrum_sweep for a raw sweep) -> watch over time
(activity_monitor) -> inspect the signal shape
(waterfall; peaks lists narrow carriers/lines) -> demodulate, listen and transcribe (listen) ->
save raw IQ for offline work (record_iq) -> offline analog demodulation (demod_iq) or raw OOK/2-FSK bit
extraction (demod_digital) -> decode known devices (decode_devices).
Cheap dongles produce spurs: a narrow, steady, unmodulated line that never changes is usually an artifact;
verify with a waterfall. Whisper transcripts of music, noise or data signals are often hallucinated, so
cross-check against the audio spectrogram. Form hypotheses, test them, and state your confidence."""


def build_server():
    from mcp.server.fastmcp import FastMCP, Image

    mcp = FastMCP("rtl-sdr", instructions=INSTRUCTIONS)
    lock = asyncio.Lock()

    def stamp():
        return dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    @mcp.tool()
    async def sdr_info() -> str:
        """Receiver details: tuner, usable frequency range, gain, local time, where recordings are saved."""
        hw = dict(await asyncio.to_thread(hardware))
        g = hw.pop("gains")
        hw["gain_range_db"] = [min(g), max(g)] if g else None
        wcli = whisper_bin()
        return json.dumps({**hw, "ppm_correction": PPM, "local_time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                           "location": {"lat": LAT, "lon": LON} if LAT and LON else None,
                           "whisper_cli": wcli, "whisper_model": str(WHISPER_MODEL),
                           "whisper_ready": bool(wcli and WHISPER_MODEL.exists()),
                           "recordings_dir": str(DATA), "max_capture_bw_mhz": 2.0}, indent=1)

    @mcp.tool()
    async def spectrum_sweep(start_mhz: float, stop_mhz: float, bin_khz: float = 0, threshold_db: float = 7):
        """Sweep a frequency range and return a spectrum plot plus a list of signals above the noise floor,
        each tagged with the likely band allocation. bin_khz = resolution (0 = auto).
        A full 24-1700 MHz sweep takes ~30-60 s."""
        check_freq(start_mhz, stop_mhz)
        span = stop_mhz - start_mhz
        bin_hz = bin_khz * 1e3 if bin_khz else max(5e3, min(200e3, span * 1e6 / 4000))
        async with lock:
            sweeps = await asyncio.to_thread(rtl_power, start_mhz, stop_mhz, bin_hz, 2)
        if not sweeps:
            return "No data from rtl_power (is the dongle connected and not in use?)"
        _, f, p = sweeps[-1]
        peaks, floor = find_peaks(f, p, threshold_db)
        img = plot_spectrum(f, p, floor, peaks, f"Spectrum {start_mhz}-{stop_mhz} MHz, bin {bin_hz / 1e3:.1f} kHz")
        text = json.dumps({"bin_khz": round(bin_hz / 1e3, 2), "noise_floor_db": round(float(np.median(p)), 1),
                           "signals": peaks}, indent=1)
        return [text, Image(data=img, format="png")]

    @mcp.tool()
    async def scan_band(start_mhz: float, stop_mhz: float, preset: str = "auto", threshold_db: float = 8,
                        integration_s: float = 2, max_signals: int = 30):
        """Scan a frequency range for active signals and return a channel/signal table plus a spectrum image.
        preset:
          auto    - fm for 87.5-108 MHz, tv for 470-790 MHz, otherwise generic
          tv      - UHF TV channels 21-60 (8 MHz raster): reports active channels with vision (lower edge +
                    1.25 MHz) and sound (vision + 5.5 MHz) SNR and a heuristic analog/wideband hint
          fm      - 87.5-108 MHz FM broadcast band: reports signal peaks
          generic - any range: reports signal peaks above the noise floor
        bin size is chosen automatically; integration_s 1-10 s per sweep. For TV, confirm a candidate with
        waterfall/listen before trusting the hint."""
        if not 0 < start_mhz < stop_mhz:
            raise ValueError("require 0 < start_mhz < stop_mhz")
        check_freq(start_mhz, stop_mhz)
        integration_s = min(max(integration_s, 1.0), 10.0)
        max_signals = int(min(max(max_signals, 1), 80))
        if preset not in ("auto", "tv", "fm", "generic"):
            raise ValueError("preset must be one of auto, tv, fm, generic")
        if preset == "auto":
            if 87.5 <= start_mhz and stop_mhz <= 108.0:
                preset = "fm"
            elif 470.0 <= start_mhz and stop_mhz <= 790.0:
                preset = "tv"
            else:
                preset = "generic"
        if preset == "tv" and not (470.0 <= start_mhz and stop_mhz <= 790.0):
            raise ValueError("tv preset covers UHF channels 21-60 only (470-790 MHz); use generic for other ranges")
        if preset == "fm" and not (87.5 <= start_mhz and stop_mhz <= 108.0):
            raise ValueError("fm preset covers 87.5-108 MHz; use generic for other ranges")
        span = stop_mhz - start_mhz
        bin_hz = max(5e3, min(200e3, span * 1e6 / 4000))
        async with lock:
            sweeps = await asyncio.to_thread(rtl_power, start_mhz, stop_mhz, bin_hz, integration_s)
        if not sweeps:
            return "No data from rtl_power (is the dongle connected and not in use?)"
        _, f, p = sweeps[-1]
        if preset == "tv":
            channels, floor = scan_tv_channels(f, p, threshold_db)
            img = plot_tv_scan(f, p, floor, channels,
                              f"UHF TV scan {start_mhz:g}-{stop_mhz:g} MHz, bin {bin_hz / 1e3:.1f} kHz")
            text = json.dumps({"preset": "tv", "range_mhz": [start_mhz, stop_mhz],
                               "bin_khz": round(bin_hz / 1e3, 2), "active_channels": len(channels),
                               "channels": channels[:max_signals],
                               "hint_note": "analog TV hint = narrow vision carrier at lower edge +1.25 MHz; "
                                            "wideband = flat energy filling the 8 MHz channel"}, indent=1)
            return [text, Image(data=img, format="png")]
        signals, floor = find_peaks(f, p, threshold_db, max_signals)
        img = plot_spectrum(f, p, floor, signals,
                            f"{preset.upper()} scan {start_mhz:g}-{stop_mhz:g} MHz, bin {bin_hz / 1e3:.1f} kHz")
        text = json.dumps({"preset": preset, "range_mhz": [start_mhz, stop_mhz],
                           "bin_khz": round(bin_hz / 1e3, 2), "noise_floor_db": round(float(np.median(p)), 1),
                           "signals": signals}, indent=1)
        return [text, Image(data=img, format="png")]

    @mcp.tool()
    async def waterfall(center_mhz: float, span_khz: float = 200, seconds: float = 5):
        """Waterfall (frequency x time spectrogram) around a frequency, returned as an image you can inspect:
        bandwidth, modulation shape, bursts, frequency hopping, periodicity. Also returns stats: occupied
        bandwidth, fraction of time active, number of bursts, SNR. span_khz up to 900, seconds 1-20."""
        check_freq(center_mhz)
        span = min(max(span_khz, 5), 900) * 1e3
        seconds = min(max(seconds, 1), 20)
        fs = 2.048e6
        async with lock:
            iq, tune = await asyncio.to_thread(capture_iq, center_mhz * 1e6, fs, seconds)
        db, freqs, noise, stats = analyze_iq(iq, fs, tune, center_mhz * 1e6, span)
        stats = {"center_mhz": center_mhz, "band": band_of(center_mhz), **stats}
        img = plot_waterfall(db, freqs, noise, center_mhz * 1e6, stats["duration_s"], stats["strongest_snr_db_avg"],
                             f"Waterfall {center_mhz} MHz ±{span / 2e3:.0f} kHz ({band_of(center_mhz)})")
        return [json.dumps(stats, indent=1), Image(data=img, format="png")]

    @mcp.tool()
    async def record_iq(center_mhz: float, seconds: float = 5, sample_rate_msps: float = 2.4) -> str:
        """Capture raw 8-bit IQ (cu8) centered on a frequency and save it under the recordings dir for offline
        analysis. seconds 1-30, sample_rate_msps 1.0-2.4 (default 2.4). Returns the saved file path, size and
        metadata. The saved stream has the configured PPM correction applied, so it is centred on center_mhz.
        Read it with numpy: np.fromfile(path, np.uint8) -> interleaved I,Q (minus 127.5)."""
        check_freq(center_mhz)
        seconds = min(max(seconds, 1), 30)
        rate = min(max(sample_rate_msps, 1.0), 2.4) * 1e6
        DATA.mkdir(parents=True, exist_ok=True)
        path = DATA / f"{stamp()}_{center_mhz:.4f}_iq.cu8"
        samples = int(rate * seconds)
        cmd = [tool_path("rtl_sdr"), "-d", DEVICE, "-f", str(int(center_mhz * 1e6)), "-s", str(int(rate)),
               "-g", gain(), *ppm_args(), "-n", str(samples), str(path)]
        async with lock:
            r = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=seconds + 30)
        if r.returncode != 0 or not path.exists():
            raise RuntimeError(f"rtl_sdr failed: {(r.stderr or r.stdout).strip()[:400]}")
        size = path.stat().st_size
        return json.dumps({"center_mhz": center_mhz, "sample_rate_msps": round(rate / 1e6, 3),
                           "seconds": round(size / 2 / rate, 2), "samples": size // 2,
                           "path": str(path), "ppm_correction": PPM}, indent=1)

    @mcp.tool()
    async def demod_iq(path: str, mode: str = "nfm", offset_khz: float = 0.0,
                       sample_rate_msps: float = 2.4, bw_khz: float = 0.0,
                       transcribe: bool = False, language: str = "auto"):
        """Offline pure-NumPy analog demodulator for a saved .cu8 IQ recording (from record_iq).
        Supports wfm, nfm, am, usb, lsb and cw without touching the RTL-SDR hardware.
        Note: sample_rate_msps must match the rate used by record_iq, as .cu8 files carry no rate metadata.
        Saves a WAV under recordings dir, optionally transcribes speech, and returns an audio spectrogram."""
        iq_path = Path(path).expanduser()
        if not iq_path.is_file():
            raise FileNotFoundError(f"IQ file not found: {iq_path}")
        fs = min(max(sample_rate_msps, 0.25), 3.2) * 1e6
        DATA.mkdir(parents=True, exist_ok=True)
        iq = await asyncio.to_thread(load_cu8, iq_path)
        audio, out_rate, meta = await asyncio.to_thread(
            demodulate_iq_analog, iq, fs, offset_khz * 1e3, mode, bw_khz * 1e3, 16000
        )
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", iq_path.stem).strip("._")[:60] or "iq"
        wav = DATA / f"{stamp()}_{safe_stem}_{mode}.wav"
        a, final_rate = write_wav(wav, audio, out_rate)
        info = {**meta, "source_iq": str(iq_path), "wav": str(wav)}
        if transcribe and len(a) > final_rate:
            whisper = whisper_bin()
            if whisper and WHISPER_MODEL.exists():
                r = await asyncio.to_thread(
                    subprocess.run,
                    [whisper, "-m", str(WHISPER_MODEL), "-l", language, "-nt", "-np", "-f", str(wav)],
                    capture_output=True, text=True, timeout=240,
                )
                info["transcript"] = " ".join(r.stdout.split()) or "(no speech recognised)"
            else:
                info["transcript"] = "(transcription unavailable: install whisper.cpp and set WHISPER_CLI/WHISPER_MODEL)"
        out = [json.dumps(info, ensure_ascii=False, indent=1)]
        if len(a) > 2048:
            out.append(Image(data=plot_audio(a, final_rate, f"IQ demod {iq_path.name} ({mode}, {offset_khz:+.1f} kHz)"), format="png"))
        return out

    @mcp.tool()
    async def demod_digital(path: str = "", freq_mhz: float = 0.0, mode: str = "auto",
                            offset_khz: float = 0.0, sample_rate_msps: float = 2.4,
                            bw_khz: float = 50.0, seconds: float = 3.0):
        """Extract raw binary 0/1 bits, hex payloads, pulse widths (us) and baud rate from OOK/ASK or 2-FSK
        digital signals (unknown remotes, sensors, custom telemetry). Provide EITHER a saved .cu8 `path`
        (offline) OR `freq_mhz` > 0 (live capture). mode: auto, ook, fsk.
        Note: when using `path`, sample_rate_msps must match the rate used by record_iq (.cu8 carries no metadata)."""
        if path:
            iq_path = Path(path).expanduser()
            if not iq_path.is_file():
                raise FileNotFoundError(f"IQ file not found: {iq_path}")
            fs = min(max(sample_rate_msps, 0.25), 3.2) * 1e6
            iq = await asyncio.to_thread(load_cu8, iq_path)
            off_hz = offset_khz * 1e3
            title = f"Digital demod {iq_path.name}"
        elif freq_mhz > 0:
            check_freq(freq_mhz)
            seconds = min(max(seconds, 0.5), 15.0)
            fs = 2.048e6
            async with lock:
                iq, tune = await asyncio.to_thread(capture_iq, freq_mhz * 1e6, fs, seconds)
            off_hz = (freq_mhz * 1e6 - tune) + offset_khz * 1e3
            title = f"Digital demod {freq_mhz} MHz"
        else:
            raise ValueError("Provide either `path` (.cu8 IQ file) or `freq_mhz` > 0 for live capture.")

        stats, bb, bits_wave, ch_fs = await asyncio.to_thread(
            demodulate_iq_digital, iq, fs, off_hz, mode, bw_khz * 1e3
        )
        if stats["signal_detected"]:
            plot_title = f"{title} ({stats['mode_detected'].upper()}, ~{stats['baud_rate']} baud)"
        else:
            plot_title = f"{title} (no signal, SNR {stats['snr_db']} dB)"
        img = plot_digital_demod(bb, bits_wave, ch_fs, stats["mode_detected"], plot_title)
        return [json.dumps(stats, indent=1), Image(data=img, format="png")]

    modes = {  # rtl_fm modulation, sample rate, audio rate, extra args
        "wfm": ("fm", 200000, 32000, ["-E", "deemp"]),
        "nfm": ("fm", 16000, 16000, []),
        "am": ("am", 16000, 16000, []),
        "usb": ("usb", 16000, 16000, []),
        "lsb": ("lsb", 16000, 16000, []),
    }

    @mcp.tool()
    async def listen(freq_mhz: float, mode: str = "wfm", seconds: float = 12, transcribe: bool = True,
                     language: str = "auto", squelch: int = 0):
        """Demodulate a frequency, save a WAV, transcribe speech (whisper.cpp, if installed) and return an
        audio spectrogram (shows speech vs music vs tones vs data like AFSK/POCSAG/DMR).
        mode: wfm (broadcast FM), nfm (walkie-talkies, ham, land mobile), am (aviation, CB), usb, lsb.
        seconds 3-60. squelch: rtl_fm squelch level (0 = off; ~50-200 for two-way radio)."""
        check_freq(freq_mhz)
        if mode not in modes:
            raise ValueError(f"mode must be one of {list(modes)}")
        seconds = min(max(seconds, 3), 60)
        m, fs, rate, extra = modes[mode]
        DATA.mkdir(parents=True, exist_ok=True)
        name = f"{stamp()}_{freq_mhz:.4f}_{mode}"
        raw, wav = DATA / f"{name}.raw", DATA / f"{name}.wav"
        cmd = [tool_path("rtl_fm"), "-d", DEVICE, "-M", m, "-f", f"{freq_mhz}M", "-s", str(fs), "-r", str(rate),
               "-g", gain(), *ppm_args(), *extra]
        if squelch:
            cmd += ["-l", str(squelch)]
        async with lock:
            with open(raw, "wb") as fh:
                await asyncio.to_thread(run_for, cmd, seconds, fh)
        audio = np.frombuffer(raw.read_bytes(), dtype=np.int16).astype(np.float32)
        raw.unlink()
        a, out_rate = write_wav(wav, audio, rate)
        info = {"freq_mhz": freq_mhz, "mode": mode, "band": band_of(freq_mhz),
                "seconds": round(len(a) / out_rate, 1), "wav": str(wav),
                "audio_rms": round(float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0, 1),
                "silence_fraction": round(float(np.mean(np.abs(a) < 50)) if len(a) else 1.0, 2)}
        if transcribe and len(a) > out_rate:
            whisper = whisper_bin()
            if whisper and WHISPER_MODEL.exists():
                r = await asyncio.to_thread(subprocess.run, [whisper, "-m", str(WHISPER_MODEL), "-l", language,
                                                             "-nt", "-np", "-f", str(wav)],
                                            capture_output=True, text=True, timeout=240)
                info["transcript"] = " ".join(r.stdout.split()) or "(no speech recognised)"
            else:
                info["transcript"] = "(transcription unavailable: install whisper.cpp and set WHISPER_CLI/WHISPER_MODEL)"
        out = [json.dumps(info, ensure_ascii=False, indent=1)]
        if len(a) > 4096:
            out.append(Image(data=plot_audio(a, out_rate, f"Audio spectrogram {freq_mhz} MHz ({mode})"), format="png"))
        return out

    @mcp.tool()
    async def activity_monitor(start_mhz: float, stop_mhz: float, minutes: float = 2, bin_khz: float = 0,
                               threshold_db: float = 8):
        """Watch a slice of spectrum for several minutes (a sweep every ~5 s) and return a frequency x time
        activity map. Finds intermittent transmitters (walkie-talkies, remotes, sensors, pagers) and reports
        when and how often each channel was active. Keep the slice under ~30 MHz; minutes 0.5-10."""
        check_freq(start_mhz, stop_mhz)
        minutes = min(max(minutes, 0.5), 10)
        span = stop_mhz - start_mhz
        bin_hz = bin_khz * 1e3 if bin_khz else max(2.5e3, min(50e3, span * 1e6 / 800))
        async with lock:
            sweeps = await asyncio.to_thread(rtl_power, start_mhz, stop_mhz, bin_hz, 5, minutes * 60)
        if len(sweeps) < 2:
            return "Not enough sweeps: narrow the range or watch longer."
        n = min(len(s[1]) for s in sweeps)
        f = sweeps[0][1][:n]
        M = np.array([s[2][:n] for s in sweeps])
        times = [s[0][-8:] for s in sweeps]
        chans, ex = activity_channels(f, M, times, threshold_db)
        img = plot_activity(ex, f, len(sweeps), threshold_db, f"Activity {start_mhz}-{stop_mhz} MHz over {minutes} min")
        text = json.dumps({"sweeps": len(sweeps), "bin_khz": round(bin_hz / 1e3, 2), "channels": chans[:40]}, indent=1)
        return [text, Image(data=img, format="png")]

    @mcp.tool()
    async def decode_devices(seconds: int = 60, freq_mhz: float = 433.92) -> str:
        """Decode packets from consumer devices with rtl_433 (200+ protocols): weather stations, temperature
        sensors, tyre pressure sensors, doorbells, remotes, utility meters. Typical: 433.92, 315, 868.3, 915 MHz.
        seconds 10-300."""
        check_freq(freq_mhz)
        seconds = int(min(max(seconds, 10), 300))
        async with lock:
            r = await asyncio.to_thread(subprocess.run, [tool_path("rtl_433"), "-d", DEVICE, "-f", f"{freq_mhz}M",
                                                         "-g", gain(), *ppm_args(), "-T", str(seconds),
                                                         "-F", "json", "-M", "level", "-M", "time:iso"],
                                        capture_output=True, text=True, timeout=seconds + 30)
        devs: dict = {}
        for line in r.stdout.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = f"{e.get('model')}|{e.get('id')}|{e.get('channel')}"
            d = devs.setdefault(key, {"model": e.get("model"), "id": e.get("id"), "packets": 0})
            d["packets"] += 1
            d["last"] = e
        return json.dumps({"freq_mhz": freq_mhz, "seconds": seconds, "devices": list(devs.values())}, indent=1)

    @mcp.tool()
    async def satellite_passes(hours: float = 24, min_elevation: float = 10, lat: float | None = None,
                               lon: float | None = None) -> str:
        """Upcoming passes of satellites receivable with an RTL-SDR: Meteor-M2-3/M2-4 (LRPT 137.9 MHz Earth
        images) and the ISS (145.800 MHz NFM voice / SSTV images). Uses SDR_LAT/SDR_LON unless lat/lon given.
        Times are local."""
        la, lo = lat if lat is not None else LAT, lon if lon is not None else LON
        if la is None or lo is None:
            return "Location unknown: pass lat/lon or set SDR_LAT and SDR_LON environment variables."
        from skyfield.api import EarthSatellite, load, wgs84
        DATA.mkdir(parents=True, exist_ok=True)
        tle = DATA / "tle.txt"
        if not tle.exists() or time.time() - tle.stat().st_mtime > 12 * 3600:
            txt = b""
            for g in ("weather", "stations"):
                url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={g}&FORMAT=tle"
                txt += await asyncio.to_thread(lambda u=url: urllib.request.urlopen(u, timeout=30).read())
            tle.write_bytes(txt)
        want = {"METEOR-M2 3": "LRPT 137.9 MHz", "METEOR-M2 4": "LRPT 137.9 MHz", "ISS (ZARYA)": "145.800 MHz NFM"}
        ts = load.timescale()
        lines = [ln.rstrip() for ln in tle.read_text().splitlines()]
        me = wgs84.latlon(float(la), float(lo))
        t0 = ts.now()
        t1 = ts.tt_jd(t0.tt + hours / 24)
        out = []
        for i in range(len(lines) - 2):
            name = lines[i].strip()
            if name not in want:
                continue
            sat = EarthSatellite(lines[i + 1], lines[i + 2], name, ts)
            times, events = sat.find_events(me, t0, t1, altitude_degrees=5)
            cur: dict = {}
            for t, ev in zip(times, events):
                if ev == 0:
                    cur = {"sat": name, "signal": want[name], "_t": t.utc_datetime(),
                           "start": t.utc_datetime().astimezone().strftime("%Y-%m-%d %H:%M")}
                elif ev == 1 and cur:
                    cur["max_elev"] = round((sat - me).at(t).altaz()[0].degrees, 1)
                elif ev == 2 and "max_elev" in cur:
                    cur["end"] = t.utc_datetime().astimezone().strftime("%H:%M")
                    if cur["max_elev"] >= min_elevation:
                        out.append(cur)
                    cur = {}
        out.sort(key=lambda p: p["_t"])
        for p in out:
            p.pop("_t")
        return json.dumps(out, indent=1)

    return mcp


def main():
    build_server().run()


if __name__ == "__main__":
    main()
