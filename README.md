# Credit Card Fraud Detection using Machine Learning and Power BI

**Course:** FIN 107 – Financial Big Data Analytics · Daffodil International University

An end-to-end fraud detection project on **1.85 million credit card transactions**: data quality checks, cleaning, behavioural feature engineering, three machine-learning models, business-focused evaluation and a Power BI dashboard.

**Dataset:** [Credit Card Transactions Fraud Detection (kartik2112) – Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection). These are simulated transactions generated with the Sparkov tool, covering Jan 2019 to Dec 2020, 999 cards, 693 merchants and a 0.52% fraud rate.

![Architecture](docs/architecture.png)

## Results (test period: 21 Jun – 31 Dec 2020, 555,719 transactions)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | False alarms | Missed frauds |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.352 | 0.443 | 0.594 | 0.507 | 1,603 | 871 |
| Random Forest | 0.996 | 0.926 | 0.899 | 0.848 | 0.873 | 205 | 326 |
| **LightGBM** | **0.999** | **0.964** | **0.967** | **0.882** | **0.922** | **65** | **253** |

LightGBM flags 1,957 transactions, of which 1,892 are real fraud. It catches **93.6% of fraud dollars** ($1.06M of $1.13M).

## Key insights
- **Night-time risk:** 84.6% of frauds happen between 22:00 and 03:59, compared with 23.2% of legitimate transactions.
- **High-value risk:** the average fraud is $530.66 against $67.65 for a legitimate transaction. Purchases above $250 have a fraud rate of 7.8–22%, against under 0.3% below $250.
- **Risky categories:** online shopping (`shopping_net`, 1.59%), `misc_net` (1.30%) and in-store grocery (`grocery_pos`, 1.26%).
- **Strongest model signals:** transaction amount, the card's spending in the previous 24 h, and the night-time flag.

## Power BI dashboard
![Fraud Overview](docs/dashboard/page1_overview.png)
![Fraud Patterns](docs/dashboard/page2_patterns.png)
![Model Performance](docs/dashboard/page3_model.png)

## Repository structure
```
├── notebooks/
│   ├── Fraud_Detection_Sparkov.ipynb   # full pipeline, with outputs (run in Google Colab)
│   └── Fraud_Detection_Sparkov.py      # same notebook as a plain script (jupytext)
├── data/README.md                      # how to get the dataset (raw CSVs not committed, ~500 MB)
├── outputs/
│   ├── figures/                        # EDA, ROC/PR curves, confusion matrices, feature importance
│   ├── data_quality.csv, model_metrics.csv, feature_importance.csv, threshold_tradeoff.csv, summary.json
│   └── powerbi/                        # small Power BI tables (the ~200 MB transaction file is produced by the notebook)
├── powerbi/Fraud_Dashboard.pbix        # Power BI dashboard
├── docs/
│   ├── architecture.png
│   ├── dashboard/                      # dashboard screenshots
│   ├── PowerBI_Dashboard_Guide.md
│   └── FIN107_Fraud_Detection_Report.pdf
├── requirements.txt
└── README.md
```

## How to run
**Google Colab (recommended)**
1. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle and upload them to `My Drive/FIN 107 Project/Dataset/`.
2. Open `notebooks/Fraud_Detection_Sparkov.ipynb` in Colab and choose **Runtime → Run all**. Allow Drive access when asked.
3. Outputs are written to `My Drive/FIN 107 Project/Outputs/`. The full run takes about 5 minutes on the free tier.

**Locally**
```bash
pip install -r requirements.txt
# put fraudTrain.csv and fraudTest.csv in ./data/
cd notebooks && jupyter notebook Fraud_Detection_Sparkov.ipynb
```

## Methodology summary
1. **Loading:** the notebook reads only the needed columns with compact types (category, float32). All 1.85M rows fit in a few hundred MB of RAM.
2. **Cleaning:** it drops the index column and personal data (names, street, card number). It strips the simulator's `fraud_` prefix from merchant names and parses dates.
3. **Features (18):** log amount, hour, weekday, night and weekend flags, age, gender, city population, customer-to-merchant distance, and per-card velocity features. The velocity features are transaction count and amount in the previous 1 h and 24 h, hours since the previous transaction, amount ÷ the card's average, amount ÷ the card's average in that category, and the card's transaction number. All behaviour features use only past transactions. A vectorised `np.searchsorted` sliding window computes them in seconds.
4. **Split by time:** train (Jan 2019 – Mar 2020), validation (Apr – Jun 2020), test (`fraudTest.csv`, Jun – Dec 2020).
5. **Models:** Logistic Regression and Random Forest with class weights, and LightGBM with `scale_pos_weight` and early stopping on validation PR-AUC.
6. **Threshold:** the F1-optimal threshold is chosen on validation and then fixed for the test set.

## Tech stack
Python 3 · pandas · NumPy · scikit-learn · LightGBM · Matplotlib/Seaborn · Google Colab + Google Drive · Power BI Desktop · GitHub
