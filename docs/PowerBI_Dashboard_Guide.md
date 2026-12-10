# Power BI Dashboard Guide – Credit Card Fraud Detection

This guide builds a 3-page dashboard from the files in `PowerBI_Data.zip`. Expect about 1.5–2 hours.

| File | What it is |
|---|---|
| `transactions_powerbi.csv` | 1,852,394 transactions (one row each). No names or card numbers. Test-period rows also carry the LightGBM `fraud_score`, `predicted_fraud` and `prediction_result` (TP = fraud caught, FN = fraud missed, FP = false alarm, TN = correct legit). |
| `model_metrics.csv` | Test-set scores of the 3 models |
| `threshold_tradeoff.csv` | Alerts, recall and precision at different thresholds (LightGBM) |
| `feature_importance.csv` | LightGBM feature importance |

---

## Step 1 – Load the data (10 min)

1. Unzip `PowerBI_Data.zip` into a folder, for example `Documents\FIN107\powerbi`.
2. Open Power BI Desktop and choose **Blank report**.
3. Go to **Home → Get data → Text/CSV**, pick `transactions_powerbi.csv` and click **Load**. It takes about a minute.
4. Repeat for `model_metrics.csv`, `threshold_tradeoff.csv` and `feature_importance.csv`.
5. Check the data types in **Table view** (the grid icon on the left), clicking each column:
   - `trans_date` → **Date**
   - `amount`, `fraud_score` → **Decimal number**
   - `hour`, `is_fraud`, `is_night`, `predicted_fraud`, `*_order` → **Whole number**
   - `month` → **Text**
6. Set the sort orders. Select the column, then go to **Column tools → Sort by column**:
   - `amount_band` → sort by `amount_band_order`
   - `age_group` → sort by `age_group_order`
   - `day_name` → sort by `day_order`
7. Go to **Model view**. The tables do **not** need relationships, so delete any Power BI created automatically.

## Step 2 – Create the measures (15 min)

Select the `transactions_powerbi` table, click **Home → New measure** and paste each line one at a time.

```DAX
Total Transactions = COUNTROWS(transactions_powerbi)
Fraud Transactions = CALCULATE([Total Transactions], transactions_powerbi[is_fraud] = 1)
Fraud Rate = DIVIDE([Fraud Transactions], [Total Transactions])
Total Amount = SUM(transactions_powerbi[amount])
Fraud Amount = CALCULATE(SUM(transactions_powerbi[amount]), transactions_powerbi[is_fraud] = 1)
Fraud Amount Share = DIVIDE([Fraud Amount], [Total Amount])
Avg Fraud Amount = CALCULATE(AVERAGE(transactions_powerbi[amount]), transactions_powerbi[is_fraud] = 1)
Avg Legit Amount = CALCULATE(AVERAGE(transactions_powerbi[amount]), transactions_powerbi[is_fraud] = 0)
Frauds Caught = CALCULATE([Total Transactions], transactions_powerbi[prediction_result] = "TP")
Frauds Missed = CALCULATE([Total Transactions], transactions_powerbi[prediction_result] = "FN")
False Alarms = CALCULATE([Total Transactions], transactions_powerbi[prediction_result] = "FP")
Detection Rate = DIVIDE([Frauds Caught], [Frauds Caught] + [Frauds Missed])
Alert Precision = DIVIDE([Frauds Caught], [Frauds Caught] + [False Alarms])
Fraud $ Caught = CALCULATE(SUM(transactions_powerbi[amount]), transactions_powerbi[prediction_result] = "TP")
Fraud $ Caught Share = DIVIDE([Fraud $ Caught], CALCULATE([Fraud Amount], transactions_powerbi[dataset] = "Test"))
```

Formatting: select each measure and use **Measure tools**:
- `Fraud Rate`, `Fraud Amount Share`, `Detection Rate`, `Alert Precision` and `Fraud $ Caught Share` → **Percentage**, 2 decimals
- Amount measures → **Currency ($)**, 0 decimals
- Counts → **Whole number** with thousands separator

## Step 3 – Page 1: "Fraud Overview" (25 min)

Rename the page (double-click the tab) to **Fraud Overview** and add a title text box: *Credit Card Fraud Overview (Jan 2019 – Dec 2020)*.

| Visual | Settings |
|---|---|
| 5 × **Card** across the top | Total Transactions, Fraud Transactions, Fraud Rate, Fraud Amount, Avg Fraud Amount |
| **Line and clustered column chart** | X-axis `month`, column y-axis `Fraud Transactions`, line y-axis `Fraud Rate` |
| **Clustered bar chart** | Y-axis `category`, X-axis `Fraud Rate`, sorted descending |
| **Donut chart** | Legend `is_night` (rename it "Night 22:00–03:59"), values `Fraud Transactions` |
| **Slicers** (Dropdown style) | `dataset`, `category`, `gender`, `state` |

## Step 4 – Page 2: "Fraud Patterns" (30 min)

| Visual | Settings |
|---|---|
| **Clustered column chart** | X `hour`, Y `Fraud Rate`. This shows the late-night spike. |
| **Clustered column chart** | X `amount_band`, Y `Fraud Rate`. Fraud jumps above $250. |
| **Clustered column chart** | X `age_group`, Y `Fraud Rate` |
| **Filled map** (or a bar chart, see the note) | Location `state`, colour saturation `Fraud Amount`. Or use a **bar chart**: top 10 `state` by `Fraud Amount` (use Filters pane → Top N = 10). |
| **Table** | `category`, Total Transactions, Fraud Transactions, Fraud Rate, Fraud Amount, Avg Fraud Amount |
| **Card** pair | Avg Fraud Amount vs Avg Legit Amount |

> **Map note:** if the map shows a "map visuals are disabled" message, go to **File → Options → Security → Use Map and Filled Map visuals** and tick it. If it still doesn't work, use the Top-10 bar chart instead.

## Step 5 – Page 3: "Model Performance" (30 min)

Add a page-level filter: drag `dataset` into **Filters on this page** and tick only **Test**.

| Visual | Settings |
|---|---|
| 4 × **Card** | Frauds Caught, Frauds Missed, False Alarms, Fraud $ Caught Share |
| **Clustered column chart** (`model_metrics` table) | X `Model`; Y `Precision`, `Recall`, `F1`, `PR-AUC` (set each to "Don't summarize" or Sum; there is one row per model) |
| **Table** (`model_metrics`) | Model, ROC-AUC, PR-AUC, Precision, Recall, F1, FP, FN |
| **Line chart** (`threshold_tradeoff`) | X `threshold`; Y `recall_%`, `precision_%`. Shows the alert trade-off. |
| **Bar chart** (`feature_importance`) | Y `feature`, X `importance_pct`, Top N = 10 |
| **Donut** | Legend `prediction_result`, values `Total Transactions`. Filter out `TN` so the small groups are visible. |

## Step 6 – Finish and capture (15 min)

1. Optional: apply a consistent theme from **View → Themes**, and use red for fraud and blue/grey for legit.
2. Save as **`Fraud_Dashboard.pbix`**.
3. Take a full-screen screenshot of each page: press **Win + Shift + S**, select the canvas, then paste into Paint and save as `page1_overview.png`, `page2_patterns.png` and `page3_model.png`.
4. Send the 3 screenshots back for the report. Put the `.pbix` in Drive and GitHub (`powerbi/` folder).

## Expected numbers (to check your visuals)

- Total transactions **1,852,394**; fraud **9,651**; fraud rate **0.52%**
- Fraud amount **$5,121,413**; average fraud **$530.66** vs average legit **$67.65**
- Page 3 (Test only): caught **1,892**, missed **253**, false alarms **65**, fraud $ caught **93.6%**
