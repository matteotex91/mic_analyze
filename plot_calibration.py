import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt

CSV_FILE = "level_calibration.csv"
THRESH_FILE = (
    "level_threshold.json"  # Opzionale: se manca, non disegna le linee di soglia
)
SAVE_PNG = "level_calibration.png"  # Imposta None per non salvare su disco
USE_REL_TIME = True  # True = t_rel_s sull'asse X, False = timestamp


def load_calibration(path: str):
    t_rel = []
    timestamps = []
    rms_db = []
    peak_db = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_rel.append(float(row["t_rel_s"]))
            timestamps.append(row["timestamp"])
            rms_db.append(float(row["rms_dbfs"]))
            peak_db.append(float(row["peak_dbfs"]))

    return (
        np.array(t_rel),
        timestamps,
        np.array(rms_db),
        np.array(peak_db),
    )


def main():
    t_rel, timestamps, rms_db, peak_db = load_calibration(CSV_FILE)

    calib = None
    if THRESH_FILE and os.path.exists(THRESH_FILE):
        with open(THRESH_FILE, "r", encoding="utf-8") as f:
            calib = json.load(f)

    fig, ax = plt.subplots(figsize=(11, 5), dpi=120)

    if USE_REL_TIME:
        x = t_rel
        xlabel = "Tempo relativo (s)"
    else:
        x = np.arange(len(timestamps))
        xlabel = "Campione (indice temporale)"

    ax.plot(x, peak_db, label="Peak (dBFS)", color="#888888", linewidth=0.9, alpha=0.7)
    ax.plot(x, rms_db, label="RMS (dBFS)", color="#1f77b4", linewidth=1.4)

    if calib:
        if "median_rms_dbfs" in calib:
            ax.axhline(
                calib["median_rms_dbfs"],
                color="#2ca02c",
                linestyle="--",
                linewidth=1.2,
                label=f"Mediana fondo ({calib['median_rms_dbfs']:.1f} dBFS)",
            )
        if "threshold_rms_dbfs" in calib:
            ax.axhline(
                calib["threshold_rms_dbfs"],
                color="#d62728",
                linestyle="-.",
                linewidth=1.5,
                label=f"Soglia ({calib['threshold_rms_dbfs']:.1f} dBFS)",
            )

    if not USE_REL_TIME and len(timestamps) > 0:
        step = max(1, len(timestamps) // 8)
        ticks = np.arange(0, len(timestamps), step)
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [timestamps[i].split("T")[-1] for i in ticks], rotation=25, ha="right"
        )

    ax.set_title("Calibrazione livello sonoro totale")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Livello (dBFS)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()

    if SAVE_PNG:
        plt.savefig(SAVE_PNG, dpi=150)
        print(f"Grafico salvato in {SAVE_PNG}")

    plt.show()


if __name__ == "__main__":
    main()
