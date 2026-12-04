import queue
import sys
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt

# --- Parametri Raw e Alta Risoluzione ---
DEVICE = None  # Sostituisci con l'indice o nome del Sandberg USB (es. "USB" o "hw:1,0" su Linux)
SAMPLE_RATE = 48000  # Frequenza nativa tipica dei mic USB (controlla con query_devices)
WINDOW_SECONDS = 10.0  # Finestra temporale di 10 secondi
HOP_SECONDS = 0.05  # Aggiornamento ogni 50 ms (20 FPS)
N_FFT = 16384  # ~2.93 Hz per bin -> ~6820 bin tra 20 Hz e 20 kHz
F_MIN = 20.0  # Hz
F_MAX = 20000.0  # Hz
DB_MIN = -100.0  # dBFS minimi
DB_MAX = 0.0  # 0 dBFS = fondo scala ADC 16-bit
USE_LOG_SCALE = True  # Metti False per scala lineare 1:1 sui bin
# ----------------------------------------

# Stampa i dispositivi disponibili all'avvio per identificare facilmente il Sandberg
print("Dispositivi audio rilevati:")
print(sd.query_devices())

hop_samples = int(round(SAMPLE_RATE * HOP_SECONDS))
n_cols = int(round(WINDOW_SECONDS / HOP_SECONDS))

freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLE_RATE)
freq_mask = (freqs >= F_MIN) & (freqs <= F_MAX)
freqs_audible = freqs[freq_mask]
n_bins = len(freqs_audible)
print(f"\nRisoluzione: {SAMPLE_RATE / N_FFT:.2f} Hz/bin | Bin visualizzati: {n_bins}")

# Finestra di Hann per ridurre lo spectral leakage mantenendo fedeltà di ampiezza
window = np.hanning(N_FFT)
window_norm = np.sum(window) / 2.0

# Buffer circolare in float64 per precisione numerica sulla FFT lunga
ring_len = max(N_FFT * 2, SAMPLE_RATE * 2)
audio_ring = np.zeros(ring_len, dtype=np.float64)
ring_idx = 0
samples_since_hop = 0

spec_db = np.full((n_bins, n_cols), DB_MIN, dtype=np.float32)
audio_queue: queue.Queue[np.ndarray] = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Audio status: {status}", file=sys.stderr)
    # Lettura diretta int16 -> normalizzazione esatta a [-1.0, +1.0) senza alterazioni
    raw_float = indata[:, 0].astype(np.float64) / 32768.0
    audio_queue.put(raw_float)


def push_samples(new_samples: np.ndarray):
    global audio_ring, ring_idx
    n = len(new_samples)
    if n >= ring_len:
        audio_ring[:] = new_samples[-ring_len:]
        ring_idx = 0
        return
    end_idx = ring_idx + n
    if end_idx <= ring_len:
        audio_ring[ring_idx:end_idx] = new_samples
    else:
        first = ring_len - ring_idx
        audio_ring[ring_idx:] = new_samples[:first]
        audio_ring[: n - first] = new_samples[first:]
    ring_idx = end_idx % ring_len


def get_latest_frame(length: int) -> np.ndarray:
    start = (ring_idx - length) % ring_len
    if start + length <= ring_len:
        return audio_ring[start : start + length].copy()
    first = ring_len - start
    return np.concatenate((audio_ring[start:], audio_ring[: length - first]))


def compute_spectrum_db(frame: np.ndarray) -> np.ndarray:
    # Rimozione del solo offset DC statico dell'ADC (senza filtri passa-alto analogici/IIR)
    frame_no_dc = frame - np.mean(frame)
    mag = np.abs(np.fft.rfft(frame_no_dc * window)) / window_norm
    mag_audible = mag[freq_mask]
    db = 20.0 * np.log10(np.maximum(mag_audible, 1e-12))
    return np.clip(db, DB_MIN, DB_MAX).astype(np.float32)


def main():
    global samples_since_hop, spec_db

    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 6), dpi=120)
    fig.canvas.manager.set_window_title("Spettrogramma Raw Sandberg USB (10 s)")

    extent = [-WINDOW_SECONDS, 0.0, freqs_audible[0], freqs_audible[-1]]
    img = ax.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="inferno",
        vmin=DB_MIN,
        vmax=DB_MAX,
        interpolation="none",  # Nessuna interpolazione grafica tra bin adiacenti
    )

    if USE_LOG_SCALE:
        ax.set_yscale("log")
        ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(F_MIN, F_MAX)

    ax.set_xlabel("Tempo relativo (s)")
    ax.set_ylabel("Frequenza (Hz)")
    ax.set_title(
        f"Spettro Raw 16-bit ({SAMPLE_RATE} Hz, N_FFT={N_FFT} -> {SAMPLE_RATE / N_FFT:.2f} Hz/bin)"
    )
    fig.colorbar(img, ax=ax, label="Livello (dBFS)")
    plt.tight_layout()

    # Apertura stream raw int16 mono
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=hop_samples,
        device=DEVICE,
        callback=audio_callback,
    )

    try:
        with stream:
            while plt.fignum_exists(fig.number):
                updated = False
                while not audio_queue.empty():
                    chunk = audio_queue.get_nowait()
                    push_samples(chunk)
                    samples_since_hop += len(chunk)

                    while samples_since_hop >= hop_samples:
                        samples_since_hop -= hop_samples
                        frame = get_latest_frame(N_FFT)
                        col_db = compute_spectrum_db(frame)
                        spec_db = np.roll(spec_db, -1, axis=1)
                        spec_db[:, -1] = col_db
                        updated = True

                if updated:
                    img.set_data(spec_db)
                    fig.canvas.draw_idle()

                plt.pause(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        plt.ioff()
        plt.close(fig)


if __name__ == "__main__":
    main()
