"""Benchmark: persistence / seasonal-naive / XGBoost vs LSTM / Transformer / Mamba
for 4-hour-ahead (16 x 15 min) solar AC-power forecasting.  Usage: python train.py [--quick]"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb

import data as D
import models as M

torch.set_num_threads(1)
H = 16
DL_MODELS = ["LSTM", "Transformer", "Mamba"]


# ---------------------------------------------------------------- metrics
def metrics(pred, w):
    """pred, w['y'] are in scaled units (fraction of plant peak). Reported on daytime targets
    (06:00-18:00) because night-time zeros would flatter every model."""
    m = D.target_daytime_mask(w["t"], H)
    err = (pred - w["y"])[m]
    kw = w["ac_scale"][:, None].repeat(H, 1)[m]
    return {"nMAE_%": float(100 * np.abs(err).mean()), "nRMSE_%": float(100 * np.sqrt((err ** 2).mean())),
            "MAE_kW": float(np.abs(err * kw).mean()), "RMSE_kW": float(np.sqrt(((err * kw) ** 2).mean()))}


def rmse_by_horizon(pred, w):
    m = D.target_daytime_mask(w["t"], H)
    e2 = np.where(m, (pred - w["y"]) ** 2, np.nan)
    return (100 * np.sqrt(np.nanmean(e2, 0))).tolist()


# ---------------------------------------------------------------- baselines
def persistence(w):
    return np.repeat(w["X"][:, -1:, 0], H, 1)


def seasonal_naive(w):
    return w["yday"]


# ---------------------------------------------------------------- XGBoost (horizon as a feature)
def xgb_features(w, use_weather=True):
    X, t, N = w["X"], w["t"], len(w["t"])
    base = [X[:, -k, 0] for k in (1, 2, 3, 4, 8, 12, 16, 24, 48, 96)]
    base += [X[:, -4:, 0].mean(1), X[:, -16:, 0].mean(1)]
    if use_weather:
        for c in (1, 2, 3):
            base += [X[:, -1, c], X[:, -4:, c].mean(1)]
    base = np.stack(base, 1)
    rows = []
    for h in range(H):
        pos = (t + h) % D.STEPS_PER_DAY
        extra = np.stack([np.full(N, h), np.sin(2 * np.pi * pos / 96), np.cos(2 * np.pi * pos / 96),
                          w["yday"][:, h]], 1)
        rows.append(np.concatenate([base, extra], 1))
    return np.concatenate(rows, 0)  # (H*N, F), ordered horizon-major


def run_xgb(win, seed):
    ftr = xgb_features(win["train"]); ytr = win["train"]["y"].T.reshape(-1)
    fva = xgb_features(win["val"]); yva = win["val"]["y"].T.reshape(-1)
    model = xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, early_stopping_rounds=40,
                             n_jobs=1, tree_method="hist")
    model.fit(ftr, ytr, eval_set=[(fva, yva)], verbose=False)
    N = len(win["test"]["t"])
    return model.predict(xgb_features(win["test"])).reshape(H, N).T


# ---------------------------------------------------------------- deep models
def run_dl(name, win, L, seed, epochs=40, bs=64, lr=2e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = win["train"], win["val"], win["test"]
    n_feat = tr["X"].shape[2]
    model = M.build(name, n_feat, L, H)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
    Xtr, ytr, Xva, yva, Xte = T(tr["X"]), T(tr["y"]), T(va["X"]), T(va["y"]), T(te["X"])
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.l1_loss(model(Xva), yva).item()
        if v < best:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return model(Xte).numpy(), sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- experiments (one stage per call)
import os
os.makedirs("results", exist_ok=True)
EPOCHS = {"LSTM": 40, "Transformer": 40, "Mamba": 25}
BS = {"LSTM": 64, "Transformer": 64, "Mamba": 128}


def save(tag, pred, w, extra=None):
    out = {"metrics": metrics(pred, w), "hz": rmse_by_horizon(pred, w)}
    out.update(extra or {})
    json.dump(out, open(f"results/{tag}.json", "w"))
    np.save(f"results/{tag}.npy", pred)
    print(tag, {k: round(v, 3) for k, v in out["metrics"].items()}, flush=True)


if __name__ == "__main__":
    a = os.sys.argv[1:]
    plants = D.load_plants("data")
    if a[0] == "base":
        win = D.build_windows(plants, L=96, H=H); te = win["test"]
        print({k: len(v["t"]) for k, v in win.items()})
        np.savez("results/test_truth.npz", y=te["y"], t=te["t"], plant=te["plant"], ac_scale=te["ac_scale"])
        save("persistence", persistence(te), te); save("seasonal_naive", seasonal_naive(te), te)
        for s in (0, 1, 2):
            save(f"xgboost_s{s}", run_xgb(win, s), te)
    elif a[0] == "dl":  # python train.py dl NAME SEED
        name, s = a[1], int(a[2])
        win = D.build_windows(plants, L=96, H=H); t0 = time.time()
        p, n = run_dl(name, win, 96, s, EPOCHS[name], BS[name])
        save(f"{name}_s{s}", p, win["test"], {"params": n, "secs": time.time() - t0})
    elif a[0] == "abl":  # python train.py abl L USE_WEATHER SEED
        L, uw, s = int(a[1]), bool(int(a[2])), int(a[3])
        win = D.build_windows(plants, L=L, H=H, use_weather=uw)
        p, n = run_dl("LSTM", win, L, s, 40, 64)
        save(f"abl_L{L}_w{int(uw)}_s{s}", p, win["test"])
