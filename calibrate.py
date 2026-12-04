import csv
import json
import queue
import sys
import time
from datetime import datetime
import numpy as np
import sounddevice as sd

# --- Parametri ---
DEVICE = None  # Indice o nome del microfono USB (None = default)
SAMPLE_RATE = 48000  # Hz
DURATION_SECONDS = 30.0  # Durata calibrazione (s)
STEP_SECONDS = 0.05  # Passo di campionamento del livello (50 ms)
WINDOW_SECONDS = 0.10  # Finestra RMS mobile (100 ms)
MAD_MULTIPLIER = 6.0  # Soglia = mediana + MAD_MULTIPLIER * sigma_robusta
MIN_ABOVE_MEDIAN_DB = 6.0  # Margine minimo in dB sopra la mediana
OUT_CSV = "level_calibration.csv"
OUT_THRESH = "level_threshold.json"
# -----------------

step_samples = max(1, int(round(SAMPLE_RATE * STEP_SECONDS)))
win_samples = max(step_samples, int(round(SAMPLE_RATE * WINDOW_SECONDS)))
n_steps = int(np.floor(DURATION_SECONDS / STEP_SECONDS))

ring = np.zeros(win_samples * 2, dtype=np.float64)
ring_idx = 0
samples_since_step = 0
audio_queue: queue.Queue[np.ndarray] = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Audio status: {status}", file=sys.stderr)
    audio_queue.put(indata[:, 0].astype(np.float64) / 32768.0)


def push_samples(x: np.ndarray):
    global ring, ring_idx
    n = len(x)
    if n >= len(ring):
        ring[:] = x[-len(ring) :]
        ring_idx = 0
        return
    end = ring_idx + n
    if end <= len(ring):
        ring[ring_idx:end] = x
    else:
        first = len(ring) - ring_idx
        ring[ring_idx:] = x[:first]
        ring[: n - first] = x[first:]
    ring_idx = end % len(ring)


def get_window(length: int) -> np.ndarray:
    start = (ring_idx - length) % len(ring)
    if start + length <= len(ring):
        return ring[start : start + length].copy()
    first = len(ring) - start
    return np.concatenate((ring[start:], ring[: length - first]))


def main():
    global samples_since_step

    print(
        f"Calibrazione livello totale per {DURATION_SECONDS:.1f} s (passo {STEP_SECONDS * 1000:.0f} ms, finestra RMS {WINDOW_SECONDS * 1000:.0f} ms)..."
    )

    rows = []
    rms_db_list = []
    peak_db_list = []

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=step_samples,
        device=DEVICE,
        callback=audio_callback,
    )

    count = 0
    t0 = time.monotonic()

    try:
        with stream:
            while count < n_steps:
                while not audio_queue.empty() and count < n_steps:
                    chunk = audio_queue.get_nowait()
                    push_samples(chunk)
                    samples_since_step += len(chunk)

                    while samples_since_step >= step_samples and count < n_steps:
                        samples_since_step -= step_samples
                        w = get_window(win_samples)
                        w = w - np.mean(w)  # Rimuove solo l'offset DC statico

                        rms = float(np.sqrt(np.mean(w**2)))
                        peak = float(np.max(np.abs(w)))
                        rms_db = 20.0 * np.log10(max(rms, 1e-12))
                        peak_db = 20.0 * np.log10(max(peak, 1e-12))

                        t_rel = count * STEP_SECONDS
                        ts = datetime.now().isoformat(timespec="milliseconds")
                        rows.append(
                            (f"{t_rel:.3f}", ts, f"{rms_db:.2f}", f"{peak_db:.2f}")
                        )
                        rms_db_list.append(rms_db)
                        peak_db_list.append(peak_db)
                        count += 1

                time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nInterrotto dall'utente, elaboro i campioni raccolti...")

    elapsed = time.monotonic() - t0
    rms_arr = np.array(rms_db_list, dtype=np.float64)
    peak_arr = np.array(peak_db_list, dtype=np.float64)

    if len(rms_arr) == 0:
        print("Nessun campione acquisito.", file=sys.stderr)
        return

    median_db = float(np.median(rms_arr))
    mad_db = float(np.median(np.abs(rms_arr - median_db)))
    robust_sigma_db = (
        1.4826 * mad_db
    )  # Equivalente alla deviazione standard per distribuzione normale
    threshold_db = float(
        max(
            median_db + MAD_MULTIPLIER * robust_sigma_db,
            median_db + MIN_ABOVE_MEDIAN_DB,
        )
    )

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_rel_s", "timestamp", "rms_dbfs", "peak_dbfs"])
        writer.writerows(rows)

    thresh_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(elapsed, 2),
        "samples": len(rms_arr),
        "median_rms_dbfs": round(median_db, 2),
        "robust_sigma_db": round(robust_sigma_db, 2),
        "p95_rms_dbfs": round(float(np.percentile(rms_arr, 95)), 2),
        "max_rms_dbfs": round(float(np.max(rms_arr)), 2),
        "max_peak_dbfs": round(float(np.max(peak_arr)), 2),
        "threshold_rms_dbfs": round(threshold_db, 2),
    }

    with open(OUT_THRESH, "w", encoding="utf-8") as f:
        json.dump(thresh_payload, f, indent=2)

    print(f"\nCompletato ({len(rms_arr)} campioni in {elapsed:.1f} s):")
    print(f"  Mediana RMS : {median_db:.2f} dBFS")
    print(f"  Sigma (MAD) : {robust_sigma_db:.2f} dB")
    print(
        f"  Max RMS     : {np.max(rms_arr):.2f} dBFS | Max Peak: {np.max(peak_arr):.2f} dBFS"
    )
    print(f"  Soglia RMS  : {threshold_db:.2f} dBFS")
    print(f"Salvati: {OUT_CSV} e {OUT_THRESH}")


if __name__ == "__main__":
    main()
