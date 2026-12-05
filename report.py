"""Aggregate results/*.json into results.md and figures/*.png."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
J = lambda p: json.load(open(p))
def runs(prefix):
    fs = sorted(glob.glob(f"results/{prefix}.json")); return [J(f) for f in fs]
def ms(rs, k):
    v = [r["metrics"][k] for r in rs]; return np.mean(v), np.std(v)

MODELS = [("Persistence (last value)", "persistence"), ("Seasonal naive (same time yesterday)", "seasonal_naive"),
          ("XGBoost", "xgboost_s*"), ("LSTM", "LSTM_s*"), ("Transformer", "Transformer_s*"), ("Mamba (simplified SSM)", "Mamba_s*")]
sn = ms(runs("seasonal_naive"), "nRMSE_%")[0]
lines = ["## Main results (test set, daytime 06:00-18:00 targets, mean ± std over seeds)\n",
         "| Model | nRMSE % | nMAE % | RMSE kW | RMSE reduction vs seasonal naive |", "|---|---|---|---|---|"]
hz = {}
for label, pre in MODELS:
    rs = runs(pre); a, s = ms(rs, "nRMSE_%"); b, bs = ms(rs, "nMAE_%"); c, cs = ms(rs, "RMSE_kW")
    pm = lambda m, sd: f"{m:.2f} ± {sd:.2f}" if len(rs) > 1 else f"{m:.2f}"
    lines.append(f"| {label} | {pm(a, s)} | {pm(b, bs)} | {c:.0f} | {100*(sn-a)/sn:+.1f}% |")
    hz[label] = np.mean([r["hz"] for r in rs], 0)
lines += ["\n## Ablation (LSTM): input window x weather features (nRMSE %, 3 seeds)\n", "| Input window | power + weather | power only |", "|---|---|---|"]
for L in (24, 48, 96):
    cells = []
    for w in (1, 0):
        rs = runs(f"LSTM_s*") if (L == 96 and w == 1) else runs(f"abl_L{L}_w{w}_s*")
        a, s = ms(rs, "nRMSE_%"); cells.append(f"{a:.2f} ± {s:.2f}")
    lines.append(f"| {L*15//60} h | {cells[0]} | {cells[1]} |")
open("results.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# Fig 1: error vs horizon
plt.figure(figsize=(7, 4))
for k, v in hz.items(): plt.plot((np.arange(16) + 1) * 15 / 60, v, marker="o", ms=3, label=k)
plt.xlabel("Forecast horizon (hours)"); plt.ylabel("Daytime RMSE (% of plant peak)")
plt.title("Error grows with horizon; learned models beat baselines"); plt.legend(fontsize=7); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/error_by_horizon.png", dpi=150); plt.close()

# Fig 2: forecast vs actual, plant 4135001, horizon 1h and 4h
T = np.load("results/test_truth.npz"); y, t, plant = T["y"], T["t"], T["plant"]
P = {"XGBoost": np.load("results/xgboost_s0.npy"), "Transformer": np.load("results/Transformer_s0.npy"),
     "Seasonal naive": np.load("results/seasonal_naive.npy")}
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for a, h in zip(ax, (3, 15)):
    sel = np.where(plant == 4135001)[0]; sel = sel[np.argsort(t[sel])]
    sel = sel[(t[sel] + h) < (t[sel][0] + 3 * 96)]  # first ~3 test days
    x = (t[sel] + h) / 96.0
    a.plot(x, y[sel, h], "k", lw=1.5, label="Actual")
    for k, v in P.items(): a.plot(x, v[sel, h], lw=1, label=k)
    a.set_ylabel("AC power (scaled)"); a.set_title(f"Plant 4135001, {(h+1)*15//60 if h>3 else 1}h-ahead forecast" if h in (3, 15) else "")
    a.grid(alpha=.3)
ax[0].legend(fontsize=7, ncol=4); ax[1].set_xlabel("Day index (from 15 May 2020)")
plt.tight_layout(); plt.savefig("figures/forecast_vs_actual.png", dpi=150); plt.close()

# Fig 3: bar comparison
plt.figure(figsize=(7, 3.8))
names = [m[0].split(" (")[0] for m in MODELS]; vals = [ms(runs(m[1]), "nRMSE_%") for m in MODELS]
plt.bar(names, [v[0] for v in vals], yerr=[v[1] for v in vals], color=["#bbb", "#999", "#2a9d8f", "#457b9d", "#e76f51", "#8d6a9f"])
plt.ylabel("Daytime nRMSE (%)"); plt.xticks(rotation=25, ha="right"); plt.title("4-hour-ahead solar forecasting, test set")
plt.tight_layout(); plt.savefig("figures/model_comparison.png", dpi=150); plt.close()
