# LAS9 — Solana (SOL-USD) closing-price forecasting (LSTM)

> The shortcuts and the things that really matter. Not achievements — règles de métier,
> best practices, what to pay attention to. If a friend had 10 minutes before starting
> a similar project, this file is what you'd tell them.

## Context in one paragraph

Forecasting the next-day close of a very volatile crypto asset (Solana) with an LSTM, end to end
from a free data source. The real difficulty isn't the network — it's doing the time-series
plumbing correctly: pulling clean data, engineering indicators, windowing into sequences, and
splitting **chronologically** so you don't cheat. "Success" was a sane, honest model (R² ≈ 0.81 on
a chronological test set), not a magic price oracle — crypto is close to a random walk and any claim
of precise price prediction should be treated with suspicion.

## The things that really matter (3–7 max)

1. **Split time series chronologically — never shuffle.**
   Random train/test splits leak the future into the past and inflate every metric. This project
   splits by date, which is the single most important correctness decision in financial forecasting.

2. **Fit the scaler on train only — this project's real bug.**
   The `MinMaxScaler` here is fit on the *whole* dataset before splitting, so test-set extremes bleed
   into the scaling. It's a small but real leak. Rule: fit the scaler on train, then `transform` test
   with it. Worth stealing the mistake as a lesson.

3. **On near-random-walk assets, a good R² is not a money printer.**
   R² ≈ 0.81 sounds great, but next-day price is dominated by the previous close; a model can look
   accurate while mostly predicting "≈ yesterday." Evaluate against a naïve last-value baseline before
   believing the model adds value.

4. **Window length is a real hyperparameter.**
   The 56-day lookback defines how much history each prediction sees. It trades context against sample
   count and training cost — tune it deliberately, don't just pick a round number.

5. **Dropout is doing heavy lifting on noisy financial data.**
   `Dropout(0.4)` after each LSTM is aggressive but appropriate — financial series are noisy and LSTMs
   overfit fast. Watch the validation-loss spikes (they're the noise talking), not just the final number.

## Shortcuts

- **`yfinance`** gives you clean OHLCV with one `yf.download('SOL-USD', ...)` — no API key, no scraping.
- **Rolling-window indicators in pandas**: SMA (`rolling().mean()`), Bollinger (`mean ± 2*std`), and a
  short `compute_rsi` are a few lines each and materially help the model.
- **`MinMaxScaler` + a small sequence builder** is the whole preprocessing story; save the fitted
  scaler so you can `inverse_transform` predictions back to real prices.
- Save the model (`.h5`) after training so next-day inference doesn't require retraining.

## Traps — what to pay attention to

- **Scaler-before-split leakage** (see point 2) — the classic, easy-to-miss one.
- **Inverse-transforming a single column.** Predictions come back scaled; you must rebuild a full-width
  array to `inverse_transform` and then pick the `Close` column. Off-by-one on the column index gives
  silently wrong prices.
- **NaNs from rolling indicators.** SMA/RSI/Bollinger produce leading NaNs; `dropna()` before
  sequencing or the first windows are garbage.
- **Validation loss is spiky on crypto.** Don't early-stop on a single bad epoch — the noise is real;
  look at the trend.

## What I'd do differently

- Fit the scaler on the training split only (fix the leak).
- Add a **naïve baseline** (predict yesterday's close) and report the LSTM's improvement over it — the
  only honest way to show the model earns its complexity.
- Use walk-forward / expanding-window validation instead of one fixed split.
- Predict returns or direction instead of raw price; raw-price R² flatters trivial models.

## Worth stealing

- `solana_lstm_forecasting.ipynb` (data + features) — the `yfinance` download + pandas technical
  indicators block. Drop-in for any OHLCV asset.
- `solana_lstm_forecasting.ipynb` (sequencing) — the MinMaxScaler + 56-day windowing + chronological
  split pattern. Reusable for any univariate/multivariate time-series forecast.
- The stacked-LSTM regressor template (`LSTM→Dropout→LSTM→Dropout→Dense→Dense`, Adam/MSE) — a solid
  starting architecture for sequence regression.
