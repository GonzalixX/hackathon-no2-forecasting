# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "matplotlib", "scikit-learn", "xgboost"]
# ///
"""README figures, light and dark, from the data in this repository.

    uv run make_figures.py

Re-trains the hackathon's XGBoost model exactly as in ``hack.ipynb`` (same
features, same 75/25 chronological split, same hyper-parameters) so the
validation comparison against two naive baselines is computed on the same
hours, and draws the forecast that was submitted (``mi_prediccion_no2.csv``).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "docs" / "media"
STATION = 28079027  # the hackathon's target station
THEMES = {
    "dark": dict(bg="#0d1117", fg="#c9d1d9", mu="#8b949e", grid="#21262d", obs="#58a6ff", xgb="#f0883e", b1="#3fb950", b2="#bc8cff", cmap="magma"),
    "light": dict(bg="#ffffff", fg="#1f2328", mu="#59636e", grid="#eaeef2", obs="#0969da", xgb="#bc4c00", b1="#1a7f37", b2="#8250df", cmap="rocket_r"),
}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(HERE / "no-2-madrid-forecast" / "contaminacion_201805.csv", parse_dates=["Fecha"])
    data = data[data["Validacion_Code"] == "V"].drop(columns=["Validacion_Code"])
    no2 = data[(data["Estacion_Code"] == STATION) & (data["Magnitud_Abrev"] == "NO2")].copy()
    return data, no2


def validation(no2: pd.DataFrame) -> pd.DataFrame:
    d = no2.copy()
    d["hour"], d["weekday"] = d["Fecha"].dt.hour, d["Fecha"].dt.dayofweek
    for k in (1, 2, 3, 24):
        d[f"lag_{k}"] = d["Valor"].shift(k)
    feats = ["hour", "weekday", "lag_1", "lag_2", "lag_3", "lag_24"]
    X_tr, X_va, y_tr, y_va = train_test_split(d[feats], d["Valor"], test_size=0.25, shuffle=False)
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42).fit(X_tr, y_tr)
    train = d.loc[X_tr.index]
    profile = train.groupby(["weekday", "hour"])["Valor"].mean()
    preds = {
        "XGBoost (lags + calendar)": model.predict(X_va),
        "Same hour yesterday (lag 24)": X_va["lag_24"].to_numpy(),
        "Weekday × hour mean": [profile.get((w, h), np.nan) for w, h in zip(X_va["weekday"], X_va["hour"])],
    }
    rows = []
    for name, p in preds.items():
        m = ~np.isnan(np.asarray(p, dtype=float))
        y, p = y_va.to_numpy()[m], np.asarray(p, dtype=float)[m]
        rows.append((name, np.sqrt(mean_squared_error(y, p)), mean_absolute_error(y, p), r2_score(y, p)))
    return pd.DataFrame(rows, columns=["model", "RMSE", "MAE", "R2"])


def style(t: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "no2",
        "axes.facecolor": t["bg"], "figure.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["fg"], "axes.labelcolor": t["fg"], "xtick.color": t["mu"], "ytick.color": t["mu"],
        "axes.edgecolor": t["mu"], "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    svg = path.read_text(encoding="utf-8")
    path.write_text(svg.replace("font-family: 'DejaVu Sans'", "font-family: 'DejaVu Sans', 'Segoe UI', Helvetica, Arial, sans-serif"), encoding="utf-8")


def fig_forecast(t: dict, mode: str, no2: pd.DataFrame) -> None:
    obs = no2[no2["Fecha"] >= "2018-05-25"]
    xgb = pd.read_csv(HERE / "mi_prediccion_no2.csv", parse_dates=["Fecha"])
    prof = pd.read_csv(HERE / "media_semanal_junio.csv", parse_dates=["Fecha"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.grid(axis="y", color=t["grid"])
    ax.set_axisbelow(True)
    ax.axvspan(pd.Timestamp("2018-06-01"), xgb["Fecha"].max(), color=t["xgb"], alpha=0.07, lw=0)
    ax.plot(obs["Fecha"], obs["Valor"], color=t["obs"], lw=1.8, label="Observed (last week of May)")
    ax.plot(prof["Fecha"], prof["Valor"], color=t["b2"], lw=1.4, ls="--", label="Baseline: weekday × hour mean")
    ax.plot(xgb["Fecha"], xgb["Valor"], color=t["xgb"], lw=2.0, label="Submitted forecast (XGBoost)")
    ax.axvline(pd.Timestamp("2018-06-01"), color=t["mu"], ls=":", lw=1)
    ax.text(pd.Timestamp("2018-06-01 03:00"), ax.get_ylim()[1] * 0.95, "forecast horizon: 168 h →", color=t["mu"], fontsize=9, va="top")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("NO₂ (µg/m³)")
    ax.set_title(f"Station {STATION}: one week observed, one week forecast hour by hour", loc="left", fontweight="bold", color=t["fg"], pad=10)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), labelcolor=t["fg"])
    save(fig, f"forecast-{mode}.svg")


def fig_profile(t: dict, mode: str, no2: pd.DataFrame) -> None:
    d = no2.assign(hour=no2["Fecha"].dt.hour, weekday=no2["Fecha"].dt.dayofweek)
    grid = d.pivot_table(index="weekday", columns="hour", values="Valor", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11, 3.2))
    cmap = "magma" if mode == "dark" else "YlOrRd"
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_yticks(range(7))
    ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("mean NO₂ (µg/m³)")
    cb.outline.set_visible(False)
    ax.set_title("Weekly rhythm at the target station: rush hours and quieter weekends (May 2018)", loc="left", fontweight="bold", color=t["fg"], pad=10)
    save(fig, f"weekly-profile-{mode}.svg")


def fig_corr(t: dict, mode: str, data: pd.DataFrame) -> None:
    wide = data.groupby(["Magnitud_Abrev", "Fecha"])["Valor"].mean().unstack(0)
    wide = wide.dropna(axis=1, thresh=int(len(wide) * 0.8))
    order = ["NO2", "NOx", "NO", "CO2", "BEN", "TOL", "EBE", "PM10", "PM2.5", "SO2", "TCH", "CH4", "NMHC", "O3"]
    cols = [c for c in order if c in wide.columns]
    c = wide[cols].corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = c.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.55 else "#1f2328")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).outline.set_visible(False)
    ax.set_title("Pollutants move together (city-wide hourly means)", loc="left", fontweight="bold", color=t["fg"], pad=10)
    save(fig, f"correlation-{mode}.svg")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data, no2 = load()
    print(validation(no2).round(2).to_string(index=False))
    for mode, t in THEMES.items():
        style(t)
        fig_forecast(t, mode, no2)
        fig_profile(t, mode, no2)
        fig_corr(t, mode, data)


if __name__ == "__main__":
    main()
