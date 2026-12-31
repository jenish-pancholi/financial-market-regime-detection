# Financial Market Regime Detection
Unsupervised regime analysis. **Research and educational tool, not investment advice.**

## Run
    pip install -r requirements.txt pytest
    python3 main.py          # downloads data, walk-forward, saves models
    python3 -m pytest
    streamlit run home.py

## Method
- Data: Yahoo Finance daily adjusted OHLCV via yfinance. Gaps are not filled.
- Features: log return, 21-day volatility, 63-day momentum, 50/200-day average ratio, drawdown.
- HMM and GMM state count chosen by BIC; K-Means for comparison. HMM probabilities are forward-filtered.
- Labels come from each state's training return and volatility (see config).
- Walk-forward: expanding window, refit every 252 sessions.

## Deploy (Streamlit Community Cloud)
Train locally (Python 3.12), commit `models/` and `outputs/reports/`, set `home.py` as the entry point.

## Results
From the run on data through 2026-12-21. Walk-forward figures are out-of-sample.

### NIFTY 50 (13 folds, 3194 out-of-sample days)

| Model | Mean switch rate | Next-day vol, high-vol regimes | Next-day vol, low-vol regimes |
|---|---|---|---|
| HMM | 1.7% | 33.3% | 14.5% |
| GMM | 4.7% | 38.9% | 13.9% |
| KMeans | 4.7% | 50.8% | 14.6% |

### S&P 500 (14 folds, 3314 out-of-sample days)

| Model | Mean switch rate | Next-day vol, high-vol regimes | Next-day vol, low-vol regimes |
|---|---|---|---|
| HMM | 3.0% | 29.4% | 12.6% |
| GMM | 6.4% | 31.2% | 14.2% |
| KMeans | 2.5% | 30.6% | 13.0% |

- Volatility labels held out-of-sample: every model had higher next-day volatility in its high-vol regimes, on both indices.
- Trend labels (Bullish, Bearish, Sideways) describe the training period. Do not read them as a direction forecast: for the S&P 500, out-of-sample HMM "Bearish" days had a positive average same-day return.
- Same-day returns by regime are partly circular, because that day's return is a model input.
- BIC chose 4 states, the largest allowed, in every walk-forward fold, so a wider range is worth testing.
- Data check: Yahoo S&P 500 closes matched FRED within 0.12% on 2,511 shared days.

## Limitations
Daily data only. Regimes describe the past and do not forecast direction. Yahoo may rate-limit or revise data.
Volume features are not used. Retrain to add an instrument: `python main.py --ticker RELIANCE.NS`.

## Screenshots

### Home
![Home dashboard](assets/screenshots/01_home.png)

### Regime detection
![Regime detection](assets/screenshots/02_regime_detection.png)

### Volatility analysis
![Volatility analysis](assets/screenshots/03_volatility.png)

### Regime transitions
![Regime transitions](assets/screenshots/04_transitions.png)

### Model comparison
![Model comparison](assets/screenshots/05_model_comparison.png)

### Walk-forward evaluation
![Walk-forward evaluation](assets/screenshots/06_walk_forward.png)
