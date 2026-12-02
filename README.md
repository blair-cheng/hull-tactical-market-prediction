# Hull Tactical Market Prediction: Mirror of History Strategy

A market-timing strategy for Kaggle's [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction) competition. For each trading day it finds the most similar market window in history and sets the S&P 500 position from what happened in the 20 days after that window.

**Result**: ranked **top 6.5%, 240 of 3,677**. [Kaggle notebook](https://www.kaggle.com/code/blaircheng/notebookca7e4ed738?scriptVersionId=286053037)

## Relation to Mirror of History
This project applies the retrieval idea from [Financial News RAG / Mirror of History](https://github.com/blair-cheng/financial-news-rag-bigquery), built for Kaggle's BigQuery AI hackathon. Mirror of History embeds weekly news and macro text with `text-embedding-004` and retrieves similar weeks with BigQuery `VECTOR_SEARCH`. This version replaces the text embedding with a 5-dimensional numeric market fingerprint, so it runs inside Kaggle's offline, time-limited inference API.

## How It Works
1. **Features**: five daily features, standardized with `StandardScaler`.

   | Feature | Meaning | Transform |
   |---|---|---|
   | `E1` | economic cycle | daily change |
   | `S1` | market sentiment | daily change |
   | `V1` | volatility | daily change |
   | `risk_free_rate` | rate environment | 5-day mean / 252-day mean |
   | `market_forward_excess_returns` | excess return | daily change, lagged value at inference |

2. **Fragment library**: 1,265 historical 5-day windows, one every 5 days from `date_id` 2652 to 9027. Each fragment stores its feature vector plus the mean and volatility of the next 20 days' excess returns.
3. **Retrieval**: cosine similarity against fragments that end before the current date, so no future data is used. The single closest fragment is selected.
4. **Position**: if that fragment's next-20-day mean excess return is above 0.001, the position is 2.0, a 2x long position. Otherwise it is 0.0, fully in the risk-free asset. If a feature is missing on a test day, the position falls back to 1.0, fully invested in the market.

Validation Sharpe ratio: 1.36, with a 2.0 position on 37.8% of days.

## Files
| File | Purpose |
|---|---|
| `mirror_of_history_hull_tactical.ipynb` | Submission notebook: feature engineering, fragment library, similarity search, `predict()` and the Kaggle inference server |

## Running on Kaggle
1. Add the competition data, which provides `train.csv`.
2. Run all cells. The notebook builds the fragment library from `train.csv` and saves `fragments.csv`, `embeddings.npy` and `scaler.pkl` to the working directory.
3. During scoring, `kaggle_evaluation` calls `predict()` once per test day.

**Stack**: Python, pandas, NumPy, Polars, scikit-learn

## License
MIT
