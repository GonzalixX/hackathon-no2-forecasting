<p align="center">
  <img src="docs/media/banner.svg" alt="NO₂ forecasting in Madrid" width="100%"/>
</p>

A hackathon from the MSc in Big Data at ICAI. We got one month of hourly readings from Madrid's air-quality network (May 2018) and had to forecast NO₂ at one station (`28079027`) hour by hour for the next 7 days, 168 values in total.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/forecast-dark.svg"/>
    <img src="docs/media/forecast-light.svg" alt="Observed NO₂ for the last week of May, followed by the XGBoost forecast and a weekday-hour baseline for the first week of June" width="100%"/>
  </picture>
</p>

## The data

`no-2-madrid-forecast/contaminacion_201805.csv` has about 113k rows, one per station, pollutant and hour (`Estacion_Code, Magnitud_Abrev, Fecha, Validacion_Code, Valor`). I only kept the rows marked `V` (validated).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/weekly-profile-dark.svg"/>
    <img src="docs/media/weekly-profile-light.svg" alt="Mean NO₂ by weekday and hour: peaks at 7-9 h and late evening on weekdays, lower at weekends" width="100%"/>
  </picture>
</p>

NO₂ in Madrid is mostly traffic. It peaks during the morning rush (7-9 h) and again late in the evening, and it's lower at weekends, so the hour, the day of the week and the last few hours are the obvious features. The other traffic pollutants (NOx, NO, benzene, toluene) follow the same pattern across the city, and ozone goes the other way because NO consumes it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/correlation-dark.svg"/>
    <img src="docs/media/correlation-light.svg" alt="Correlation matrix of the city-wide hourly means of 14 pollutants" width="560"/>
  </picture>
</p>

## Model

In [`hack.ipynb`](hack.ipynb):

- Features: `hour`, `weekday` and NO₂ lagged by 1, 2, 3 and 24 hours.
- Split: chronological, 75/25 (no shuffling, it's a time series).
- Model: `XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6)`.
- Output: 168 hourly values for 1-7 June 2018 in [`mi_prediccion_no2.csv`](mi_prediccion_no2.csv), in the format of `solution_example.csv`.

On the validation part (the last 25 % of May), compared with two simple baselines on the same hours:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| XGBoost (lags + calendar) | 13.19 | 9.31 | 0.59 |
| Mean by weekday and hour | 20.82 | 14.87 | -0.02 |
| Same hour the day before | 26.47 | 19.71 | -0.66 |

The baselines are computed by [`make_figures.py`](make_figures.py), which retrains the notebook's model with the same settings and gets the same numbers.

## Forecasting notebook

[`examen_forecasting.ipynb`](examen_forecasting.ipynb) is the notebook I prepared for the course's forecasting exam. It goes through the usual methods one by one on a few datasets (unemployment, fuel prices, daily electricity demand): STL decomposition, SARIMA (with Box-Cox, ADF, ACF/PACF and Ljung-Box), SARIMAX, and then an MLP, a simple RNN and an LSTM with Keras.

<table>
<tr>
<td width="50%"><img src="docs/media/notebook/stl-decomposition.png" alt="STL decomposition of the unemployment series"/><p align="center"><sub>STL decomposition</sub></p></td>
<td width="50%"><img src="docs/media/notebook/sarima-forecast.png" alt="SARIMA forecast with its confidence band"/><p align="center"><sub>SARIMA forecast</sub></p></td>
</tr>
<tr>
<td><img src="docs/media/notebook/lstm-loss.png" alt="LSTM training and validation loss"/><p align="center"><sub>LSTM loss</sub></p></td>
<td><img src="docs/media/notebook/lstm-forecast.png" alt="LSTM predictions against actual daily demand"/><p align="center"><sub>LSTM vs actual demand</sub></p></td>
</tr>
</table>

On the electricity demand data the MLP got the lowest test MAE (10.3), ahead of the RNN (16.4) and the LSTM (17.3).

## Running it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels xgboost
jupyter lab hack.ipynb
```

The figures and the validation table in this README come from `uv run make_figures.py` (the dependencies are declared in the script).

## Files

| File | Content |
|---|---|
| [`hack.ipynb`](hack.ipynb) | The hackathon: exploration, correlations, XGBoost and the June forecast |
| [`examen_forecasting.ipynb`](examen_forecasting.ipynb) | Decomposition, SARIMA, SARIMAX, MLP, RNN, LSTM |
| [`utils_forecasting.py`](utils_forecasting.py) | Helper functions from the course (diagnostics and plots) |
| `no-2-madrid-forecast/` | May 2018 data and the submission template |
| `mi_prediccion_no2.csv` | The submitted forecast |
| `media_semanal_junio.csv`, `primera_semana_junio.csv`, `ultimos_7_dias_mayo.csv` | Weekday-hour baseline, seasonal naive baseline and the last observed week |
| [`make_figures.py`](make_figures.py) | Script for the README figures |
