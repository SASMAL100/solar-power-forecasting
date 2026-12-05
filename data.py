"""Data loading and windowing for the solar forecasting benchmark.

Dataset: "Solar Power Generation Data" (Ani Kannal, Kaggle) -- two grid-connected PV plants
in India, 34 days (15 May - 17 Jun 2020), 15-minute samples, 22 inverters per plant plus a
plant-level weather sensor. This copy is the merged train+test CSV published at
github.com/duffyis/SolarPowerGeneration. Only the RAW columns are used here; all
pre-engineered columns in that CSV are ignored and features are rebuilt in this file.
Please cite the original Kaggle source if you publish results.
"""
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/duffyis/SolarPowerGeneration/main/"
RAW_COLS = ["Time", "PlantID", "SOURCE_KEY", "AC_POWER", "AmbientTemperature",
            "ModuleTemperature", "Irradiation"]
STEPS_PER_DAY = 96  # 15-minute resolution
DAYTIME = (24, 72)  # grid positions 06:00..18:00 inclusive (96 steps per day)


def download(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    tr, te = os.path.join(data_dir, "Training_Data.csv"), os.path.join(data_dir, "test.csv")
    if not os.path.exists(tr):
        zp = os.path.join(data_dir, "train.zip")
        urllib.request.urlretrieve(BASE + "Training_Data.csv.zip", zp)
        zipfile.ZipFile(zp).extract("Training_Data.csv", data_dir)
    if not os.path.exists(te):
        urllib.request.urlretrieve(BASE + "Test_Data.csv", te)
    return tr, te


def load_plants(data_dir="data"):
    """Returns {plant_id: DataFrame on a complete 15-min grid} with columns
    ac (mean AC kW per reporting inverter), irr, amb, mod."""
    tr, te = download(data_dir)
    raw = pd.concat([pd.read_csv(tr, usecols=RAW_COLS), pd.read_csv(te, usecols=RAW_COLS)])
    raw = raw.drop_duplicates()
    raw["Time"] = pd.to_datetime(raw["Time"], format="%d/%m/%Y %H:%M")
    out = {}
    for pid, g in raw.groupby("PlantID"):
        s = g.groupby("Time").agg(ac=("AC_POWER", "mean"), irr=("Irradiation", "mean"),
                                  amb=("AmbientTemperature", "mean"),
                                  mod=("ModuleTemperature", "mean"))
        grid = pd.date_range("2020-05-15 00:00", "2020-06-17 23:45", freq="15min")
        s = s.reindex(grid)
        # only short gaps (<= 2 h) are interpolated; longer gaps stay NaN and those windows are dropped
        s = s.interpolate(limit=8, limit_area="inside")
        out[int(pid)] = s
    return out


def build_windows(plants, L=96, H=16, use_weather=True, split_days=(24, 28)):
    """Sliding windows. Input: past L steps. Target: next H steps of AC power.
    Splits are chronological (days 0-23 train, 24-27 val, 28-33 test); a window is assigned to a
    split only if its whole target lies inside that split. Scaling statistics come from train only.
    Every window needs t >= 96 so that all L settings share identical samples."""
    seg_of = lambda i: 0 if i < split_days[0] * STEPS_PER_DAY else (1 if i < split_days[1] * STEPS_PER_DAY else 2)
    # --- scaling stats from training period only
    tr_end = split_days[0] * STEPS_PER_DAY
    ac_scale = {p: s["ac"].iloc[:tr_end].quantile(0.999) for p, s in plants.items()}
    cat = pd.concat([s.iloc[:tr_end] for s in plants.values()])
    amb_m, amb_s = cat["amb"].mean(), cat["amb"].std()
    mod_m, mod_s = cat["mod"].mean(), cat["mod"].std()
    irr_max = cat["irr"].max()

    out = {k: {"X": [], "y": [], "yday": [], "t": [], "plant": []} for k in range(3)}
    for pid, s in plants.items():
        T = len(s)
        tod = np.arange(T) % STEPS_PER_DAY
        cols = [s["ac"].values / ac_scale[pid]]
        if use_weather:
            cols += [s["irr"].values / irr_max, (s["amb"].values - amb_m) / amb_s,
                     (s["mod"].values - mod_m) / mod_s]
        cols += [np.sin(2 * np.pi * tod / STEPS_PER_DAY), np.cos(2 * np.pi * tod / STEPS_PER_DAY)]
        X = np.stack(cols, 1).astype(np.float32)
        ac = X[:, 0]
        for t in range(STEPS_PER_DAY, T - H + 1):
            if seg_of(t) != seg_of(t + H - 1):
                continue
            w, y = X[t - L:t], ac[t:t + H]
            yd = ac[t - STEPS_PER_DAY:t - STEPS_PER_DAY + H]
            if np.isnan(w).any() or np.isnan(y).any() or np.isnan(yd).any():
                continue
            k = seg_of(t)
            for key, v in (("X", w), ("y", y), ("yday", yd), ("t", t), ("plant", pid)):
                out[k][key].append(v)
    names = ["train", "val", "test"]
    res = {}
    for k, n in enumerate(names):
        d = {key: np.array(v) for key, v in out[k].items()}
        d["ac_scale"] = np.array([ac_scale[p] for p in d["plant"]], dtype=np.float32)
        res[n] = d
    return res


def target_daytime_mask(t, H=16):
    """Boolean (N, H): True where the forecast target falls between 06:00 and 18:00."""
    pos = (t[:, None] + np.arange(H)[None, :]) % STEPS_PER_DAY
    return (pos >= DAYTIME[0]) & (pos <= DAYTIME[1])
