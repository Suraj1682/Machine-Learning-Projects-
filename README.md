# Machine Learning Projects

Smaller machine learning and deep learning experiments. Each notebook opens directly in Google Colab through its badge.

## LSTM stock price forecasting (univariate)

[`DL_07_LSTM_Univariate_Stock_Market_Prediction.ipynb`](DL_07_LSTM_Univariate_Stock_Market_Prediction.ipynb)

Forecasts the daily closing price of Reliance Industries (NSE) from five years of daily price history.

| | |
|---|---|
| Data | Reliance Industries daily OHLC, 5 years (`RELIANCE_5yrs.csv`, uploaded at runtime) |
| Input | Min-max scaled closing price, sliding window of the previous 10 trading days |
| Model | 2 stacked LSTM layers (100 units each) → Dense(25) → Dense(1), TensorFlow/Keras |
| Validation | Chronological split: the model trains on the earlier part of the series and is tested on the later, unseen period, so it never sees future prices during training |
| Output | Actual vs. predicted closing-price plot for the test period, plus a recursive 10-day-ahead forecast |

**Limitations:** this is a single-variable price model. It ignores volume, news and market-wide factors, and recursive multi-day forecasts compound their own errors. It is a learning exercise in sequence modelling, not a trading signal.

## More work

- **[indic-nanogpt](https://github.com/Suraj1682/indic-nanogpt):** a Marathi + Hindi GPT trained from scratch, covering the data pipeline, tokenizer, DDP training, evaluation and serving.
- **Portfolio:** production work in agentic AI, RAG, OCR and model engineering at [suraj1682.github.io](https://suraj1682.github.io).
