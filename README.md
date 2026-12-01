# ShopSense AI

ShopSense AI is a local, interactive e-commerce analytics application for understanding customer purchasing behavior, discovering customer segments, and recommending relevant products. It is built with Streamlit and real data processing and machine-learning workflows; the dashboard is not a static mockup.

## Project Introduction

The application combines order-level transaction data into customer-level Recency, Frequency and Monetary (RFM) metrics. A reproducible K-Means model segments customers, behavior-based rules translate cluster profiles into readable personas, and TF-IDF with cosine similarity finds related products. Each page uses the active sample dataset or a validated uploaded CSV.

## Project Objectives

- Calculate customer RFM metrics from transaction records.
- Cluster shoppers using scaled RFM features and explain segments with customer personas.
- Explore customer, product, order and revenue metrics interactively.
- Recommend catalog products using calculated content similarity.
- Evaluate cluster candidates using inertia, silhouette score and centroid cohesion.
- Accept, clean and validate e-commerce CSV uploads and export processed reports.

## Problem Statement

E-commerce teams often have transaction records but lack a clear view of customer value and purchase behavior. ShopSense AI turns line-item data into practical segments and product discovery signals, helping teams identify loyal customers, spot customers at risk, and explore catalog relationships without paid APIs or external credentials.

## Technologies Used

- Python, Streamlit
- Pandas, NumPy
- Scikit-learn (StandardScaler, K-Means, TF-IDF, cosine similarity, silhouette score)
- Plotly, Matplotlib, Seaborn
- Joblib for persisted model artifacts

## Machine Learning Algorithms

### RFM customer segmentation

Each customer is represented by:

- **Recency:** days since their most recent order, measured relative to the day after the latest transaction in the active dataset.
- **Frequency:** number of distinct invoices/orders.
- **Monetary:** total line-item sales value (`Quantity × UnitPrice`).

The three non-negative features are transformed with `log1p`, standardized with `StandardScaler`, and clustered with K-Means (`random_state=42`, `n_init=10`). The default dashboard model uses up to five clusters. Cluster numbers have no business meaning; persona labels are inferred from each cluster's median RFM behavior and relative profile.

### Customer personas

- **Champions:** recent, frequent, high-value customers.
- **Loyal Customers:** consistent repeat purchasers.
- **Potential Loyalists:** recently active shoppers with room to grow.
- **At Risk:** previously valuable customers whose last order was longer ago.
- **Hibernating:** customers with low recent activity and lower historical value.

The persona descriptions explain typical actions; actual assignments are calculated from the data and may not include every persona in every dataset.

### Product recommendation method

Product name, category and description text are combined and vectorized with TF-IDF. Cosine similarity ranks products related to a selected item. Customer recommendations aggregate product vectors from that customer's purchase history and exclude items already purchased. The displayed scores are calculated similarities, not generated or randomized values.

## Evaluation Metrics

- **Inertia:** sum of squared distances to the K-Means cluster centers. Compare its decrease as K increases to find diminishing returns (the elbow).
- **Silhouette score:** measures cluster separation and cohesion; higher values indicate better-separated clusters.
- **Cluster cohesion:** reports customer distances to their assigned centroid in standardized log-RFM space; lower average distance indicates a tighter cluster.
- **Elbow method:** the evaluation page compares candidate K values and reports the strongest normalized elbow bend alongside the K with the highest silhouette score.

## Dataset Description

The reproducible sample data contains:

- 650 customer records.
- 120 catalog products across six categories.
- 4,200 orders and multiple product lines per order (more than 2,000 transaction rows).
- Synthetic purchasing patterns for frequent buyers, high spenders, occasional buyers, inactive shoppers and newer customers.

Transaction CSV uploads must contain `CustomerID`, `InvoiceNo`, `InvoiceDate`, `ProductID`, `ProductName`, `Category`, `Quantity` and `UnitPrice`. The application removes exact duplicates, drops rows that cannot form valid transactions, converts dates and numeric fields, and calculates `TransactionAmount`. Invalid files show an explanation and are not activated.

## Folder Structure

```text
ShopSense-AI/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── customers.csv
│   ├── products.csv
│   └── transactions.csv
├── models/
│   ├── kmeans_model.pkl
│   └── scaler.pkl
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── rfm_analysis.py
│   ├── clustering.py
│   ├── recommendation.py
│   └── evaluation.py
└── assets/
    └── logo.png
```

Sample CSVs and model artifacts are included. If any sample data or model artifact is missing, the application regenerates the data and initializes the model locally.

## Installation (Windows PowerShell)

Open PowerShell in the project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation for this session, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate the environment again.

## Execution

With the virtual environment activated:

```powershell
streamlit run app.py
```

Streamlit opens the local application in your browser. The app does not require API keys, paid services or a database.

## Expected Results

- Overview cards and charts calculated from actual transaction rows.
- RFM values, K-Means assignments and behavior-derived personas for each customer.
- Interactive customer filtering, 2D/3D visualizations and cluster profiles.
- Similar-product and customer-history recommendations with cosine similarity scores.
- Candidate-K inertia/silhouette evaluation and cluster cohesion summaries.
- CSV validation, cleaning details, processed RFM output and downloadable reports.

## Screenshots

Capture screenshots from the running local application and add them to this section as desired.
