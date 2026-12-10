# Fresh-food demand forecasting for an online grocer

Forecast daily sales for every fresh product in each of an online grocer's 7 warehouses,
14 days ahead, so that purchase quantities reduce both waste and stock-outs.

Data: Kaggle "Rohlik Sales Forecasting Challenge v2" (Rohlik, Czech online grocer):
5,390 product × warehouse daily series, 2020-08-01 to 2024-06-02, with prices,
discounts and stock availability. The data is not included in this repo; see "How to run".

## Problem definition


|                     |                                                                                                        |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| Decision            | Purchase quantity per product and warehouse                                                            |
| Forecast            | Daily sales for days t+1 … t+14, made after day t                                                     |
| Horizon             | 14 days = 7-day supplier lead time + 7-day planning cycle (assumed)                                    |
| Grain               | warehouse × product × day                                                                            |
| Competition metric  | WMAE = Σ w·\|actual − forecast\| / Σ w (one weight per series)                                     |
| Also reported       | WAPE; bias = Σ forecast / Σ actual − 1 (by warehouse and forecast week)                             |
| Baseline            | Seasonal naive (same weekday, most recent week before the origin): WMAE 35.93 on the final holdout     |
| Validation          | Rolling-origin backtests; final holdout 2024-05-20 to 2024-06-02 used once                             |
| Proof in production | Category-level randomised pilot within warehouses, difference-in-differences on availability and waste |

## Data decisions

- Sales are censored when availability < 1 (24.3% of rows); treatments are compared in the stock-out section.
- Missing days (19.2% of each series' lifetime) mostly follow a sell-out; they are treated as missing, not zero.
- Only information known at the forecast origin is used. Prices, discounts, the listing plan and holidays
  are planned ahead. `total_orders` is in the test file but is not known in advance in reality,
  so the production model uses only past values; a competition mode that uses the supplied values is reported separately for comparison with the leaderboard.

## Limitations

- Sales units are not documented and are mostly non-integer.
- No waste or stock-on-hand data; waste cost is simulated with assumed costs.


## How to run

```bash
uv sync                                     # install the locked environment
uvx --with six kaggle auth login            # once
uvx --with six kaggle competitions download rohlik-sales-forecasting-challenge-v2 -p data/raw --unzip
uv run pytest
```
