# E-Commerce Product Price Prediction Using Neural Networks

Machine Learning case study: predict product prices from descriptions and attributes
using neural networks, compared with Ridge regression and Random Forest.

**Dataset:** Mercari Price Suggestion Challenge (Kaggle) -
https://www.kaggle.com/c/mercari-price-suggestion-challenge/data
The data is not included in this repository. Log in to Kaggle, accept the competition
rules, download `train.tsv` and place it in the project folder.

## Models
| Model | Input |
|---|---|
| Ridge Regression (baseline) | sparse TF-IDF + one-hot + numeric |
| Random Forest | 100 SVD components + ordinal categories + numeric |
| MLP-A (1 hidden layer, 128 units) | sparse TF-IDF + one-hot + numeric |
| MLP-B (2 hidden layers, 256-64 units) | sparse TF-IDF + one-hot + numeric |

Target: log(1 + price). Metrics: MAE, RMSE, R2 (log), RMSLE. Split: 70/15/15, seed 42.

## Run
```bash
pip install -r requirements.txt
python mercari_price_prediction.py --data train.tsv --n 200000 --out results
```
Outputs go to `results/`: `figures/*.png`, `metrics.csv`, `tokens.json`.
Use `--n 0` to train on the full file (slow, needs a lot of RAM).

## Fill the report with your results
```bash
python fill_report.py --template report/ML_Case_Study_Report_DRAFT.docx \
                      --results results --out report/ML_Case_Study_Report_FINAL.docx
```

## Structure
```
mercari_price_prediction.py   EDA, preprocessing, models, evaluation, figures
fill_report.py                inserts results and figures into the Word report
report/                       Word case-study report
requirements.txt
```
