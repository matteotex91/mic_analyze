import csv
import json
import os
import queue
import sys
import time
from datetime import datetime
import numpy as np
import sounddevice as sd

# --- Parametri ---
DEVICE = None  # Indice o nome del microfono USB (None = default)
SAMPLE_RATE = 48000  # Hz
STEP_SECONDS = 0.05  # Passo di controllo (50 ms)
WINDOW_SECONDS = 0.10  # Finestra RMS (100 ms)
OVERRIDE_THRESHOLD_DB = (
    None  # Es. -35.0 per forzare una soglia manuale, oppure None per leggere il JSON
)
MIN_EVENT_DURATION_S = 0.05  # Ignora superamenti lampo più corti di questa durata
HANGOVER_S = 0.20  # Mantiene aperto l'evento finché il livello non resta sotto soglia per HANGOVER_S
OUT_EVENTS_CSV = "events_report.csv"
APPEND_MODE = True  # True = accoda a file esistente senza perdere eventi passati
FSYNC_EACH_EVENT = True  # True = forza scrittura su disco immediata a ogni evento
# -----------------

with open("level_threshold.json", "r", encoding="utf-8") as f:
    calib = json.load(f)

threshold_db = (
    float(OVERRIDE_THRESHOLD_DB)
    if OVERRIDE_THRESHOLD_DB is not None
    else float(calib["threshold_rms_dbfs"])
)
baseline_db = float(calib["median_rms_dbfs"])

step_samples = max(1, int(round(SAMPLE_RATE * STEP_SECONDS)))
win_samples = max(step_samples, int(round(SAMPLE_RATE * WINDOW_SECONDS)))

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


def render_bar(
    db: float,
    thresh: float,
    db_min: float = -80.0,
    db_max: float = 0.0,
    width: int = 40,
) -> str:
    norm = np.clip((db - db_min) / (db_max - db_min), 0.0, 1.0)
    t_norm = np.clip((thresh - db_min) / (db_max - db_min), 0.0, 1.0)
    filled = int(round(norm * width))
    t_pos = min(width - 1, int(round(t_norm * width)))

    chars = ["#" if i < filled else "-" for i in range(width)]
    chars[t_pos] = "|"
    return "[" + "".join(chars) + "]"


def write_row_immediate(writer: csv.writer, file_handle, row: list):
    writer.writerow(row)
    file_handle.flush()
    if FSYNC_EACH_EVENT:
        try:
            os.fsync(file_handle.fileno())
        except OSError:
            pass


def finalize_event(ev: dict, writer: csv.writer, file_handle):
    duration = ev["end_mono"] - ev["start_mono"]
    if duration < MIN_EVENT_DURATION_S:
        return
    mean_rms = float(np.mean(ev["rms_samples"]))
    max_rms = float(np.max(ev["rms_samples"]))
    max_peak = float(np.max(ev["peak_samples"]))
    above_thresh_db = max_rms - threshold_db
    above_base_db = max_rms - baseline_db

    write_row_immediate(
        writer,
        file_handle,
        [
            ev["start_iso"],
            ev["end_iso"],
            f"{duration:.2f}",
            f"{mean_rms:.2f}",
            f"{max_rms:.2f}",
            f"{max_peak:.2f}",
            f"{above_thresh_db:+.2f}",
            f"{above_base_db:+.2f}",
        ],
    )
    print(
        f"\n[SALVATO] {ev['start_iso']} -> {ev['end_iso']} | dur={duration:.2f}s | "
        f"max_rms={max_rms:.1f} dBFS ({above_thresh_db:+.1f} dB vs soglia) | peak={max_peak:.1f} dBFS"
    )


def open_events_csv(path: str):
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    mode = "a" if APPEND_MODE else "w"
    f_out = open(path, mode, newline="", encoding="utf-8", buffering=1)
    writer = csv.writer(f_out)
    if not (APPEND_MODE and file_exists):
        write_row_immediate(
            writer,
            f_out,
            [
                "start_timestamp",
                "end_timestamp",
                "duration_s",
                "mean_rms_dbfs",
                "max_rms_dbfs",
                "max_peak_dbfs",
                "max_above_threshold_db",
                "max_above_baseline_db",
            ],
        )
    return f_out, writer


def main():
    global samples_since_step

    print(
        f"Monitor attivo | Baseline: {baseline_db:.2f} dBFS | Soglia: {threshold_db:.2f} dBFS"
    )
    print(
        f"Salvataggio immediato su: {OUT_EVENTS_CSV} (append={APPEND_MODE}, fsync={FSYNC_EACH_EVENT})"
    )
    print("Premi Ctrl+C per fermare.\n")

    active_event = None
    below_since_mono = None

    f_out, writer = open_events_csv(OUT_EVENTS_CSV)

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=step_samples,
        device=DEVICE,
        callback=audio_callback,
    )

    try:
        with stream:
            while True:
                while not audio_queue.empty():
                    chunk = audio_queue.get_nowait()
                    push_samples(chunk)
                    samples_since_step += len(chunk)

                    while samples_since_step >= step_samples:
                        samples_since_step -= step_samples
                        w = get_window(win_samples)
                        w = w - np.mean(w)

                        rms = float(np.sqrt(np.mean(w**2)))
                        peak = float(np.max(np.abs(w)))
                        rms_db = 20.0 * np.log10(max(rms, 1e-12))
                        peak_db = 20.0 * np.log10(max(peak, 1e-12))

                        now_mono = time.monotonic()
                        now_iso = datetime.now().isoformat(timespec="milliseconds")
                        over = rms_db >= threshold_db

                        if over:
                            below_since_mono = None
                            if active_event is None:
                                active_event = {
                                    "start_mono": now_mono,
                                    "end_mono": now_mono,
                                    "start_iso": now_iso,
                                    "end_iso": now_iso,
                                    "rms_samples": [rms_db],
                                    "peak_samples": [peak_db],
                                }
                            else:
                                active_event["end_mono"] = now_mono
                                active_event["end_iso"] = now_iso
                                active_event["rms_samples"].append(rms_db)
                                active_event["peak_samples"].append(peak_db)
                        else:
                            if active_event is not None:
                                active_event["rms_samples"].append(rms_db)
                                active_event["peak_samples"].append(peak_db)
                                if below_since_mono is None:
                                    below_since_mono = now_mono
                                elif (now_mono - below_since_mono) >= HANGOVER_S:
                                    finalize_event(active_event, writer, f_out)
                                    active_event = None
                                    below_since_mono = None

                        bar = render_bar(rms_db, threshold_db)
                        status_tag = "OVER" if active_event is not None else "OK  "
                        sys.stdout.write(
                            f"\r{status_tag} {bar} RMS: {rms_db:6.1f} dBFS | Peak: {peak_db:6.1f} dBFS | Soglia: {threshold_db:6.1f}  "
                        )
                        sys.stdout.flush()

                time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nArresto richiesto...")
    finally:
        if active_event is not None:
            finalize_event(active_event, writer, f_out)
        f_out.close()
        print(f"Report eventi salvato in {OUT_EVENTS_CSV}")


if __name__ == "__main__":
    main()
