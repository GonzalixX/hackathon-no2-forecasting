<p align="center">
  <img src="docs/media/banner.svg" alt="NO₂ forecasting in Madrid: hackathon, forecasting next week's air pollution from Madrid's sensor network" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/XGBoost-gradient_boosting-EB5E28" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/statsmodels-SARIMA%20%2F%20SARIMAX-4051b5" alt="statsmodels"/>
  <img src="https://img.shields.io/badge/Keras-RNN%20%2F%20LSTM-D00000?logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/MSc_Big_Data-ICAI-7aa2f7" alt="MSc Big Data ICAI"/>
</p>

<p align="center">
  <b>Hackathon task:</b> from one month of hourly readings of Madrid's air-quality network (May 2018),<br/>
  forecast the <b>NO₂ concentration at one station, hour by hour, for the next 7 days</b> (168 values).
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/forecast-dark.svg"/>
    <img src="docs/media/forecast-light.svg" alt="Observed NO₂ for the last week of May at station 28079027, followed by the submitted XGBoost forecast and a weekday-hour baseline for the first week of June" width="100%"/>
  </picture>
</p>

## 🔍 Exploring the data

The raw file (`no-2-madrid-forecast/contaminacion_201805.csv`, 113k rows) holds every validated hourly reading of every station and pollutant: `Estacion_Code, Magnitud_Abrev, Fecha, Validacion_Code, Valor`. Only rows flagged `V` (valid) are kept.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/weekly-profile-dark.svg"/>
    <img src="docs/media/weekly-profile-light.svg" alt="Heatmap of mean NO₂ by weekday and hour: peaks at 7-9 h and late evening on weekdays, lower on weekends" width="100%"/>
  </picture>
</p>

NO₂ is mostly traffic: it peaks at the **morning rush (7-9 h)** and again **late in the evening**, and drops on weekends. That makes **the hour, the weekday and the recent past** the natural features. Across the city, the traffic-related pollutants (NO₂, NOx, NO, benzene, toluene) rise and fall together, while **ozone moves the opposite way** (it is consumed by NO).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/correlation-dark.svg"/>
    <img src="docs/media/correlation-light.svg" alt="Correlation matrix of the city-wide hourly means of 14 pollutants; NO₂ strongly correlated with NOx, NO, CO and benzene, negatively with O₃" width="560"/>
  </picture>
</p>

## 🤖 The model

[`hack.ipynb`](hack.ipynb), target station `28079027`:

| Step | Choice |
|---|---|
| Features | `hour`, `weekday` and the lags `t-1`, `t-2`, `t-3`, `t-24` of NO₂ itself |
| Split | **chronological** 75 / 25 (no shuffling: it is a time series) |
| Model | `XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6)` |
| Forecast | 168 hourly steps for 1-7 June 2018, written to [`mi_prediccion_no2.csv`](mi_prediccion_no2.csv) in the format of `solution_example.csv` |

### Validation (last 25 % of May, same hours for every model)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **XGBoost (lags + calendar)** | **13.19** | **9.31** | **0.59** |
| Weekday × hour mean (training weeks) | 20.82 | 14.87 | -0.02 |
| Same hour yesterday (lag 24) | 26.47 | 19.71 | -0.66 |

XGBoost cuts the MAE of the two naive baselines by **37 % and 53 %**. The baseline rows are recomputed on the very same validation hours by [`make_figures.py`](make_figures.py), which re-trains the notebook's model with identical settings and reproduces its numbers exactly.

## 📚 The forecasting toolkit

[`examen_forecasting.ipynb`](examen_forecasting.ipynb) is the companion notebook for the course's forecasting exam: the same problem attacked with the classical and the neural toolbox, each step explained, on several datasets (unemployment, gas prices, daily electricity demand).

```mermaid
flowchart LR
  A["Decomposition<br/>STL · additive / multiplicative"] --> B["SARIMA<br/>Box-Cox · ADF · ACF/PACF · Ljung-Box"]
  B --> C["SARIMAX<br/>exogenous regressors"]
  C --> D["MLP<br/>lagged features"]
  D --> E["RNN<br/>Keras SimpleRNN"]
  E --> F["LSTM"]
```

<table>
<tr>
<td width="50%"><img src="docs/media/notebook/stl-decomposition.png" alt="STL decomposition of the Spanish unemployment series: trend, seasonality and residual"/><p align="center"><sub>STL decomposition: trend, seasonality, residual</sub></p></td>
<td width="50%"><img src="docs/media/notebook/sarima-forecast.png" alt="SARIMA out-of-sample forecast with its confidence band"/><p align="center"><sub>SARIMA forecast with its confidence band</sub></p></td>
</tr>
<tr>
<td><img src="docs/media/notebook/lstm-loss.png" alt="LSTM training and validation loss curves over 50 epochs"/><p align="center"><sub>LSTM training and validation loss</sub></p></td>
<td><img src="docs/media/notebook/lstm-forecast.png" alt="LSTM predictions against the actual daily electricity demand"/><p align="center"><sub>LSTM predictions vs actual daily demand</sub></p></td>
</tr>
</table>

On the daily-demand dataset the notebook reports a test MAE of **10.3** for the MLP, **16.4** for the RNN and **17.3** for the LSTM: the MLP on lagged features gave the lowest error.

## 🚀 Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels xgboost
jupyter lab hack.ipynb
```

Regenerate the figures and the validation table of this README with [`uv`](https://docs.astral.sh/uv/) (dependencies are declared inline in the script):

```bash
uv run make_figures.py
```

## 📁 Contents

| File | What it is |
|---|---|
| [`hack.ipynb`](hack.ipynb) | The hackathon: exploration, correlations, XGBoost and the June forecast |
| [`examen_forecasting.ipynb`](examen_forecasting.ipynb) | Forecasting toolkit: decomposition, SARIMA, SARIMAX, MLP, RNN, LSTM |
| [`utils_forecasting.py`](utils_forecasting.py) | Course helpers for model diagnostics and plots (grid-search error, confusion matrix, ROC...) |
| `no-2-madrid-forecast/` | Raw data of May 2018 and the submission template |
| `mi_prediccion_no2.csv` | Submitted forecast (168 hourly values) |
| `media_semanal_junio.csv`, `primera_semana_junio.csv`, `ultimos_7_dias_mayo.csv` | Weekday × hour baseline, seasonal-naive baseline and the last observed week |
| [`make_figures.py`](make_figures.py) | Figures and validation table of this README |

<p align="center"><sub>MSc in Big Data · Universidad Pontificia Comillas ICAI · built by <a href="https://github.com/GonzalixX">@GonzalixX</a></sub></p>
