import csv
import json
import os
from collections import defaultdict
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

EVENTS_CSV = "events_report.csv"
THRESH_JSON = "level_threshold.json"  # Opzionale
OUT_PNG = "agency_noise_report.png"

# Etichette e parametri di metodo mostrati nel grafico (adatta ai tuoi test)
CALIBRATION_NOTE = (
    "Metodo: intensita' sonora (dBFS) acquisita in tempo reale senza salvataggio audio/registrazioni. "
    "Soglia calibrata su impatto/passo di riferimento (-68.0 dBFS), durata minima e hangover applicati."
)


def parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def load_events(path: str):
    events = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            start = parse_iso(row["start_timestamp"])
            end = parse_iso(row["end_timestamp"])
            dur = float(row["duration_s"])
            mean_rms = float(row["mean_rms_dbfs"])
            max_rms = float(row["max_rms_dbfs"])
            max_peak = float(row["max_peak_dbfs"])
            events.append(
                {
                    "start": start,
                    "end": end,
                    "duration_s": dur,
                    "mean_rms_dbfs": mean_rms,
                    "max_rms_dbfs": max_rms,
                    "max_peak_dbfs": max_peak,
                }
            )
    return events


def main():
    if not os.path.exists(EVENTS_CSV):
        print(f"File non trovato: {EVENTS_CSV}")
        return

    events = load_events(EVENTS_CSV)
    if not events:
        print("Nessun evento presente nel CSV.")
        return

    threshold_db = -68.0
    if os.path.exists(THRESH_JSON):
        with open(THRESH_JSON, "r", encoding="utf-8") as f:
            calib = json.load(f)
            threshold_db = float(calib.get("threshold_rms_dbfs", threshold_db))

    # Aggregazione oraria (chiave: YYYY-MM-DD HH:00)
    hourly_counts = defaultdict(int)
    hourly_dur = defaultdict(float)
    for ev in events:
        hour_dt = ev["start"].replace(minute=0, second=0, microsecond=0)
        hourly_counts[hour_dt] += 1
        hourly_dur[hour_dt] += ev["duration_s"]

    hours_sorted = sorted(hourly_counts.keys())
    counts = [hourly_counts[h] for h in hours_sorted]
    total_events = len(events)
    total_dur_s = sum(ev["duration_s"] for ev in events)
    peak_rms_overall = max(ev["max_rms_dbfs"] for ev in events)

    # Colori barre orarie: evidenzia fasce notturne (22:00 - 06:59)
    bar_colors = [
        "#b2182b" if (h.hour >= 22 or h.hour < 7) else "#2166ac" for h in hours_sorted
    ]

    fig = plt.figure(figsize=(12, 7.5), dpi=150)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.25], hspace=0.32)

    # --- Pannello 1: Conteggio eventi per ora ---
    ax1 = fig.add_subplot(gs[0])
    hour_nums = mdates.date2num(hours_sorted)
    bar_width = 0.65 / 24.0  # ~65% dell'ora in giorni matplotlib

    bars = ax1.bar(
        hour_nums,
        counts,
        width=bar_width,
        align="center",
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.6,
    )
    for bar, cnt in zip(bars, counts):
        if cnt > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(counts) * 0.02,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
            )

    ax1.set_title(
        f"Report eventi sopra soglia — Totale: {total_events} eventi | "
        f"Durata cumulativa: {total_dur_s:.1f} s | Max RMS: {peak_rms_overall:.1f} dBFS",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Numero eventi / ora")
    ax1.set_ylim(0, max(counts) * 1.18 + 1)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Legenda colori fascia oraria
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(
            facecolor="#2166ac",
            edgecolor="#222222",
            label="Fascia diurna / serale presto",
        ),
        Patch(
            facecolor="#b2182b",
            edgecolor="#222222",
            label="Fascia notturna (22:00–07:00)",
        ),
    ]
    ax1.legend(handles=legend_elements, loc="upper left", frameon=True, fontsize=8.5)

    # --- Pannello 2: Intensità massima di ciascun evento nel tempo ---
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ev_times = [ev["start"] + (ev["end"] - ev["start"]) / 2 for ev in events]
    ev_max_rms = [ev["max_rms_dbfs"] for ev in events]
    ev_max_peak = [ev["max_peak_dbfs"] for ev in events]

    ax2.scatter(
        ev_times,
        ev_max_peak,
        s=14,
        color="#777777",
        alpha=0.55,
        label="Max Peak evento (dBFS)",
    )
    ax2.scatter(
        ev_times,
        ev_max_rms,
        s=22,
        color="#b2182b",
        alpha=0.85,
        label="Max RMS evento (dBFS)",
    )
    ax2.axhline(
        threshold_db,
        color="#111111",
        linestyle="--",
        linewidth=1.3,
        label=f"Soglia calibrata ({threshold_db:.1f} dBFS)",
    )

    ax2.set_ylabel("Livello massimo (dBFS)")
    ax2.set_xlabel("Orario")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate()

    # Nota a piè di pagina su privacy e metodologia
    fig.text(
        0.01,
        0.01,
        CALIBRATION_NOTE,
        fontsize=8,
        color="#333333",
        wrap=True,
    )

    plt.subplots_adjust(bottom=0.14, top=0.92, left=0.07, right=0.98)
    plt.savefig(OUT_PNG, dpi=150)
    print(f"Grafico salvato in {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
