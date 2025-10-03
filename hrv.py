#!/usr/bin/env python3
"""
hrv.py

Contactless HRV + respiration estimator for Infineon's BGT60UTR11AIP using the
Infineon Radar SDK (CW mode). If the device outputs real-only samples, we
synthesize quadrature via Hilbert to enable phase-based displacement.

Outputs (console and optional CSV):
  - Heart rate (bpm)
  - HRV time-domain metrics: SDNN, RMSSD (ms)   [requires reliable peaks]
  - Respiration rate (breaths per minute)

Author: James Covert
"""

import time, math, sys, argparse
import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Tuple, List, Optional

from scipy.signal import butter, filtfilt, find_peaks, detrend, hilbert

# ---- Infineon Radar SDK (CW) ----
try:
    from ifxradarsdk import get_version
    from ifxradarsdk.cw import DeviceCw
    try:
        from ifxradarsdk.common import ErrorFifoOverflow
    except Exception:
        class ErrorFifoOverflow(Exception): ...
except Exception:
    print("Could not import ifxradarsdk. Ensure Infineon Radar SDK Python package is installed.", file=sys.stderr)
    raise


# ---------------------------
# Config
# ---------------------------

@dataclass
class Config:
    # Acquisition
    window_seconds: float = 20.0
    report_period: float = 2.0
    max_frames: int = 0                 # 0 = run until Ctrl+C
    fs_fallback: float = 1000.0

    # Bands (Hz)
    heart_band: Tuple[float, float] = (0.6, 3.0)   # ~36–180 bpm
    resp_band:  Tuple[float, float] = (0.05, 0.6)  # ~3–36 brpm
    antenna_select_band: Tuple[float, float] = (0.08, 3.0)

    # Filters / detection
    bp_order: int = 4
    min_rr_s: float = 0.33              # ~180 bpm max
    max_rr_s: float = 1.5               # ~40 bpm min

    # Radar params
    fc_hz: float = 60e9                 # 60 GHz center

    # I/O
    plot: bool = False
    debug: bool = False
    csv_path: Optional[str] = None
    apply_config: bool = True

CFG = Config()


# ---------------------------
# DSP utilities
# ---------------------------

def butter_bandpass(low, high, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [max(1e-6, low/nyq), min(0.999999, high/nyq)], btype="bandpass")
    return b, a

def apply_bandpass(x, fs, band, order=4):
    b, a = butter_bandpass(band[0], band[1], fs, order)
    return filtfilt(b, a, x)

def unwrap_phase_displacement(x_complex: np.ndarray, fc_hz: float) -> np.ndarray:
    """Convert complex baseband to displacement (meters) via phase."""
    phase = np.unwrap(np.angle(x_complex))
    lam = 3e8 / fc_hz
    return (lam / (4.0 * math.pi)) * phase

def tkeo(x: np.ndarray) -> np.ndarray:
    """Teager-Kaiser Energy Operator (emphasizes pulsatile energy)."""
    y = np.empty_like(x)
    if len(x) < 3:
        y[:] = 0
        return y
    y[1:-1] = x[1:-1]**2 - x[:-2]*x[2:]
    y[0] = y[1]; y[-1] = y[-2]
    return y

def ensure_complex(frames_any: np.ndarray) -> np.ndarray:
    """
    Accepts frames shaped (num_rx, N). If real, converts each row to
    an analytic signal via Hilbert, returning complex64.
    """
    arr = np.asarray(frames_any)
    if np.iscomplexobj(arr):
        return arr.astype(np.complex64, copy=False)
    if arr.ndim == 1:
        analytic = hilbert(arr.astype(np.float32))
        return analytic[np.newaxis, :].astype(np.complex64)
    out = [hilbert(arr[i].astype(np.float32)) for i in range(arr.shape[0])]
    return np.vstack(out).astype(np.complex64)


# ---------------------------
# Robust sanitation helpers (NEW)
# ---------------------------

def _sanitize_displacement(x: np.ndarray) -> Optional[np.ndarray]:
    """
    Ensure finite, well-scaled displacement:
    - Interpolate over NaN/Inf runs.
    - Robustly clip extreme spikes (±20*MAD).
    Returns cleaned array (float64) or None if not enough finite data.
    """
    x = np.asarray(x, dtype=np.float64)

    finite = np.isfinite(x)
    if finite.sum() < max(16, int(0.1 * x.size)):
        return None
    if not np.all(finite):
        idx = np.arange(x.size)
        x[~finite] = np.interp(idx[~finite], idx[finite], x[finite])

    # Robust clip to suppress huge outliers that can overflow downstream
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    x = np.clip(x, med - 20.0 * mad, med + 20.0 * mad)
    return x

def _safe_detrend(x: np.ndarray) -> np.ndarray:
    """
    Detrend with a fallback if SciPy's lstsq hits numerical issues.
    """
    try:
        return detrend(x)
    except Exception:
        # Linear detrend fallback
        t = np.arange(x.size, dtype=np.float64)
        A = np.column_stack([t, np.ones_like(t)])
        try:
            coef, *_ = np.linalg.lstsq(A, x, rcond=None)
            return x - (A @ coef)
        except Exception:
            # Last resort
            return x - np.median(x)


# ---------------------------
# Adaptive normalization + spectrum
# ---------------------------

def _normalize_and_stats(disp_m: np.ndarray, fs: float, band: Tuple[float, float]):
    """
    Bandpass, detrend (safe), robust-normalize; return (x_norm, robust_amp, dom_f_Hz, snr_db).
    - robust_amp ~ robust std via MAD
    - dom_f_Hz from in-band FFT peak (with edge-avoid margin)
    - snr_db is crude spectral SNR around the dominant bin
    """
    # Sanitize raw displacement first
    x0 = _sanitize_displacement(disp_m)
    if x0 is None:
        return np.array([]), np.nan, np.nan, np.nan

    # Filter, then re-sanitize (just in case), then safe detrend
    x = apply_bandpass(x0, fs, band, order=CFG.bp_order)
    x = _sanitize_displacement(x)
    if x is None:
        return np.array([]), np.nan, np.nan, np.nan
    x = _safe_detrend(x)

    # Robust z via MAD
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    xz = 0.6745 * (x - med) / mad

    # FFT dominant frequency (avoid band edges to prevent snapping)
    win = np.hanning(len(xz))
    X = np.fft.rfft(xz * win)
    f = np.fft.rfftfreq(len(xz), 1.0 / fs)

    eps = 0.02  # Hz margin to avoid hard edges
    lo = max(band[0] + eps, 0.0)
    hi = max(band[1] - eps, lo + 1e-6)
    band_mask = (f >= lo) & (f <= hi)

    if np.any(band_mask):
        mag2 = np.abs(X[band_mask])**2
        dom_idx = np.argmax(mag2)
        dom_f = float(f[band_mask][dom_idx])
        signal_pow = float(np.max(mag2))
        noise_pow = float(np.mean(np.delete(mag2, dom_idx))) if mag2.size > 1 else 1e-12
        snr_db = 10.0 * np.log10((signal_pow + 1e-12) / (noise_pow + 1e-12))
    else:
        dom_f, snr_db = np.nan, np.nan

    robust_amp = 0.6745 * mad
    return xz, robust_amp, dom_f, snr_db


# ---------------------------
# Metric extraction (adaptive + spectral fallback)
# ---------------------------

def compute_respiration(disp_m: np.ndarray, fs: float):
    xz, robust_amp, dom_f, snr_db = _normalize_and_stats(disp_m, fs, CFG.resp_band)
    if xz.size == 0:
        return np.nan, np.array([])

    # Adaptive peak parameters
    min_dist = int(fs / (CFG.resp_band[1] * 1.3))  # margin to prevent double-counting
    prom = max(0.04, 0.15 * (robust_amp if np.isfinite(robust_amp) else 1.0))

    peaks, _ = find_peaks(xz, distance=max(1, min_dist), prominence=prom)

    # Peak-based estimate (preferred)
    if len(peaks) >= 2:
        ibi = np.diff(peaks) / fs
        resp_bpm = 60.0 / np.median(ibi)
        return float(resp_bpm), ibi

    # Spectral fallback (rate only)
    if np.isfinite(dom_f) and dom_f > 0:
        resp_bpm = 60.0 * dom_f
        return float(resp_bpm), np.array([])

    return np.nan, np.array([])

def compute_hr_hrv(disp_m: np.ndarray, fs: float):
    xz, robust_amp, dom_f, snr_db = _normalize_and_stats(disp_m, fs, CFG.heart_band)
    if xz.size == 0:
        return np.nan, np.nan, np.nan, np.array([])

    # Use TKEO to accentuate beats, then lightly smooth
    xe = tkeo(xz)
    if len(xe) >= 5:
        xe = np.convolve(xe, np.ones(5)/5.0, mode="same")

    min_dist = int(CFG.min_rr_s * fs)
    prom = max(0.04, 0.12 * (robust_amp if np.isfinite(robust_amp) else 1.0))

    peaks, _ = find_peaks(xe, distance=max(1, min_dist), prominence=prom)

    # Peak-based estimate (preferred, needed for HRV)
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        rr = rr[(rr >= CFG.min_rr_s) & (rr <= CFG.max_rr_s)]
        if len(rr) >= 2:
            hr_bpm = 60.0 / np.median(rr)
            rr_ms = rr * 1000.0
            sdnn_ms = float(np.std(rr_ms, ddof=1)) if len(rr_ms) > 1 else np.nan
            diff_rr = np.diff(rr_ms)
            rmssd_ms = float(np.sqrt(np.mean(diff_rr**2))) if len(diff_rr) > 0 else np.nan
            return float(hr_bpm), sdnn_ms, rmssd_ms, rr

    # Spectral fallback (rate only; HRV remains NaN)
    if np.isfinite(dom_f) and dom_f > 0:
        hr_bpm = 60.0 * dom_f
        return float(hr_bpm), np.nan, np.nan, np.array([])

    return np.nan, np.nan, np.nan, np.array([])


# ---------------------------
# Device helpers
# ---------------------------

def get_sample_rate_hz(adc_config) -> float:
    for name in ["sample_rate_Hz", "sample_rate", "fs_Hz", "fs"]:
        try:
            if hasattr(adc_config, name):
                v = getattr(adc_config, name)
                if isinstance(v, (int, float)) and v > 0:
                    return float(v)
            if hasattr(adc_config, "_get_field"):
                v = adc_config._get_field(name)
                if isinstance(v, (int, float)) and v > 0:
                    return float(v)
        except Exception:
            pass
    return CFG.fs_fallback

def choose_best_antenna(frames_complex: np.ndarray, fs: float, band: Tuple[float, float]):
    """Pick RX channel with highest band-limited displacement variance."""
    num_rx, _ = frames_complex.shape
    scores: List[float] = []
    for i in range(num_rx):
        disp = unwrap_phase_displacement(frames_complex[i], CFG.fc_hz)
        disp_bp = apply_bandpass(disp, fs, band, order=CFG.bp_order)
        scores.append(np.var(disp_bp))
    return int(np.argmax(scores)), scores


# ---------------------------
# CLI
# ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Contactless HRV + Respiration (BGT60UTR11AIP, CW mode)")
    p.add_argument("--window", type=float, default=CFG.window_seconds, help="Rolling window seconds (default 20)")
    p.add_argument("--report", type=float, default=CFG.report_period, help="Report period seconds (default 2)")
    p.add_argument("--frames", type=int, default=CFG.max_frames, help="Stop after N frames (0 = run until Ctrl+C)")
    p.add_argument("--plot", action="store_true", help="Show live plots")
    p.add_argument("--csv", type=str, default=None, help="Write metrics to CSV path")
    p.add_argument("--no-config", action="store_true", help="Do not modify baseband/ADC config; use current device settings")
    p.add_argument("--debug", action="store_true", help="Print band SNR and dominant frequencies")
    return p.parse_args()


# ---------------------------
# Main
# ---------------------------

def main():
    args = parse_args()
    CFG.window_seconds = args.window
    CFG.report_period = args.report
    CFG.max_frames = args.frames
    CFG.plot = args.plot
    CFG.csv_path = args.csv
    CFG.apply_config = not args.no_config
    CFG.debug = args.debug

    print("Radar SDK Version:", get_version())

    # Optional plotting
    if CFG.plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig_hr, ax_hr = plt.subplots()
        ax_hr.set_title("Heart-band signal (normalized)")
        ax_hr.set_xlabel("samples"); ax_hr.set_ylabel("a.u.")
        line_hr, = ax_hr.plot([], [])
        fig_resp, ax_resp = plt.subplots()
        ax_resp.set_title("Resp-band signal (normalized)")
        ax_resp.set_xlabel("samples"); ax_resp.set_ylabel("a.u.")
        line_resp, = ax_resp.plot([], [])

    # Optional CSV
    csv_f = None
    if CFG.csv_path:
        csv_f = open(CFG.csv_path, "w", buffering=1)
        csv_f.write("timestamp,rx,hr_bpm,sdnn_ms,rmssd_ms,resp_bpm\n")

    with DeviceCw() as device:
        sensor_info = device.get_sensor_information()
        baseband_config = device.get_baseband_config()
        adc_config = device.get_adc_config()
        test_config = device.get_test_signal_generator_config()

        if CFG.apply_config:
            # Keep analog baseband wide; do digital filtering in software
            try:
                setattr(baseband_config, "hp_cutoff_Hz", getattr(baseband_config, "hp_cutoff_Hz", 80_000))
                setattr(baseband_config, "lp_cutoff_Hz", getattr(baseband_config, "lp_cutoff_Hz", 500_000))
            except Exception:
                pass
            device.set_baseband_config(baseband_config)
            device.set_adc_config(adc_config)
            device.set_test_signal_generator_config(test_config)

        fs = get_sample_rate_hz(adc_config)
        print(f"Sample rate (Hz): {fs:.2f}")
        device.start_signal()
        print("Streaming... (Ctrl+C to stop)")

        buf_samples = int(CFG.window_seconds * fs)
        rx_buffers: Optional[List[deque]] = None
        last_report = time.time()
        frame_count = 0

        try:
            while True:
                if CFG.max_frames and frame_count >= CFG.max_frames:
                    break

                try:
                    frame = device.capture_frame()
                    if frame_count == 0:
                        print("DEBUG num_rx,N:", frame.shape, "complex?", np.iscomplexobj(frame))
                except ErrorFifoOverflow:
                    print("FIFO overflow; reduce frame size or increase read rate.")
                    break

                frame = np.asarray(frame)
                num_rx, N = frame.shape
                frame_count += 1

                if rx_buffers is None:
                    rx_buffers = [deque(maxlen=buf_samples) for _ in range(num_rx)]

                # Extend per-RX buffers (real or complex; we'll ensure complex later)
                for rx in range(num_rx):
                    rx_buffers[rx].extend(np.asarray(frame[rx]))

                filled = len(rx_buffers[0])
                if filled < buf_samples:
                    if frame_count % 10 == 0:
                        pct = 100.0 * filled / buf_samples
                        print(f"  Warming up buffer: {filled}/{buf_samples} samples ({pct:4.1f}%)...")
                    continue

                # Build array and ensure complex (Hilbert if needed)
                frames_arr = np.vstack([np.asarray(rb) for rb in rx_buffers])
                frames_complex = ensure_complex(frames_arr)

                # Select best antenna and compute displacement
                best_rx, _ = choose_best_antenna(frames_complex, fs, CFG.antenna_select_band)
                x_complex = frames_complex[best_rx]
                disp_m = unwrap_phase_displacement(x_complex, CFG.fc_hz)

                # Early sanitize to avoid propagating garbage
                disp_m = _sanitize_displacement(disp_m)
                if disp_m is None:
                    if CFG.debug:
                        print("DEBUG: displacement not finite enough; skipping this window.")
                    last_report = time.time()
                    continue

                # Metrics
                resp_bpm, _ = compute_respiration(disp_m, fs)
                hr_bpm, sdnn_ms, rmssd_ms, _ = compute_hr_hrv(disp_m, fs)

                # Optional debug diagnostics
                if CFG.debug:
                    _, _, heart_f, heart_snr = _normalize_and_stats(disp_m, fs, CFG.heart_band)
                    _, _, resp_f,  resp_snr  = _normalize_and_stats(disp_m, fs, CFG.resp_band)
                    print(f"DEBUG bands | heart_dom={heart_f:.3f} Hz ({heart_f*60:.1f} bpm) SNR={heart_snr:.1f} dB | "
                          f"resp_dom={resp_f:.3f} Hz ({resp_f*60:.1f} brpm) SNR={resp_snr:.1f} dB")

                now = time.time()
                if now - last_report >= CFG.report_period:
                    print(f"[rx{best_rx}] HR: {hr_bpm:5.1f} bpm | SDNN: {sdnn_ms:6.1f} ms | "
                          f"RMSSD: {rmssd_ms:6.1f} ms | Resp: {resp_bpm:5.1f} bpm")
                    if csv_f:
                        csv_f.write(f"{int(now*1000)},{best_rx},{hr_bpm:.3f},{sdnn_ms:.3f},{rmssd_ms:.3f},{resp_bpm:.3f}\n")
                    last_report = now

                if CFG.plot:
                    import matplotlib.pyplot as plt
                    xh = apply_bandpass(disp_m, fs, CFG.heart_band, CFG.bp_order)
                    xh = (xh - np.mean(xh)) / (np.std(xh) + 1e-9)
                    line_hr.set_data(np.arange(len(xh)), xh)
                    ax_hr.relim(); ax_hr.autoscale_view()

                    xr = apply_bandpass(disp_m, fs, CFG.resp_band, CFG.bp_order)
                    xr = (xr - np.mean(xr)) / (np.std(xr) + 1e-9)
                    line_resp.set_data(np.arange(len(xr)), xr)
                    ax_resp.relim(); ax_resp.autoscale_view()
                    plt.pause(0.001)

        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            if csv_f:
                csv_f.close()
            try:
                del frame
            except Exception:
                pass

    print("Done.")

if __name__ == "__main__":
    main()
