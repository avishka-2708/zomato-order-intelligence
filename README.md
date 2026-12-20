# Zomato Order Intelligence Platform

An end-to-end machine learning capstone project focused on delivery-time prediction, cancellation-risk modelling, customer intelligence, and an AI-assisted customer support system.

**Project status:** Parts A–D completed; Part E (serving, MLOps, and responsible AI) not implemented.

## 1. Project Overview

Food delivery platforms need to make several decisions using order data: estimate delivery times, identify orders at risk of cancellation, understand customer behaviour, recommend restaurants, and respond to customer support queries.

This project builds a reproducible machine learning pipeline using synthetic Zomato-style data. It combines predictive modelling, customer analytics, recommendation techniques, and retrieval-based support assistance.

All datasets are synthetically generated for this academic project. They do not contain real Zomato customer or operational data.

## 2. Project Objectives

- Clean and audit raw order data.
- Build a regression model to predict delivery time.
- Develop a classification model to estimate cancellation risk.
- Analyse customer segments and detect anomalous orders.
- Build a restaurant recommendation system.
- Develop a support-ticket triage and policy-question answering system using retrieval and guardrails.

## 3. Project Structure

```text
zomato-order-intelligence/
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── anomaly_truth.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── train.csv
│   └── test.csv
│
├── src/
│   ├── cleaning.py
│   ├── features.py
│   └── cancellation.py
│
├── scripts/
│   ├── partC_intelligence.py
│   ├── partD_batch2.py
│   ├── partD_batch3.py
│   └── partD_build_index.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   └── cancel_threshold.json
│
├── prompts/
│   ├── triage_zero_shot.txt
│   ├── triage_few_shot.txt
│   ├── rag_answer.txt
│   └── judge_rubric.txt
│
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
│
├── reports/
│   ├── partC_customer_intelligence.md
│   ├── partD_batch1.md
│   └── partD_batch2.md
│
├── requirements.txt
└── README.md
```

*The structure above lists the main project files; additional supporting files may be present in the repository.*

## 4. Technologies Used

| Area | Tools and Libraries |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Imbalanced classification | Imbalanced-learn |
| Model persistence | Joblib |
| Customer segmentation | K-Means clustering |
| Anomaly detection | Isolation Forest |
| Recommendation | Collaborative filtering |
| Retrieval | ChromaDB, Sentence Transformers |
| Evaluation | Precision, Recall, F1-score, PR-AUC, RMSE, MAE, R² |

## 5. Implementation and Results

### Part A — Data Foundation and Statistical Audit

- Generated synthetic order, restaurant, customer, interaction, and support-ticket datasets.
- Removed duplicate and invalid records.
- Standardised data types and categorical values.
- Created training and testing datasets for model development.

The cleaned dataset contains 11,960 records after removing 400 duplicate rows.

### Part B — Predictive Modelling

**Delivery-Time Prediction**

A machine learning regression pipeline was developed to estimate order delivery time.

| Metric | Result |
|---|---:|
| RMSE | 6.12 minutes |
| MAE | 4.66 minutes |
| R² | 0.828 |
| Baseline RMSE | 14.75 minutes |
| RMSE reduction | 58.54% |

**Cancellation-Risk Prediction**

A classification pipeline was developed to identify orders with a higher probability of cancellation. The classification threshold was selected using a business-cost approach.

| Metric | Result |
|---|---:|
| PR-AUC | 0.2452 |
| Precision | 0.2005 |
| Recall | 0.4905 |
| F1-score | 0.2847 |
| Selected threshold | 0.6618 |

### Part C — Customer Intelligence

This section covers:

- Customer segmentation using clustering.
- Anomaly detection for unusual order baskets.
- Restaurant recommendation using interaction data.

Detailed findings are documented in the Part C report.

### Part D — Support Assistant

A retrieval-based support assistant was developed to handle support-ticket classification and policy-related questions.

Key components include:

- Zero-shot and few-shot ticket triage.
- Policy document retrieval.
- Dense, BM25, and hybrid retrieval evaluation.
- Input and output guardrails.
- Response evaluation using a defined judging rubric.

**Retrieval results**

| Method | Hit@3 | MRR |
|---|---:|---:|
| Dense retrieval | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7439 |
| Hybrid reranking | 0.8750 | 0.7439 |

The implementation uses a deterministic fallback for some assistant responses rather than a locally hosted generative language model.

### Part E — Serving, MLOps and Responsible AI

This section was not completed as part of the final implementation. API integration, Docker deployment, monitoring, drift detection, and fairness evaluation are therefore outside the scope of the submitted implementation.

## 6. Reproducing the Project

Run all commands from the repository root.

### Step 1: Clone the repository

```powershell
git clone YOUR_PUBLIC_REPOSITORY_URL
cd zomato-order-intelligence
```

### Step 2: Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 4: Set the project path

```powershell
$env:PYTHONPATH = (Get-Location).Path
```

### Step 5: Run the project scripts

Run the data-generation, cleaning, and modelling scripts in their original implementation order, followed by the customer-intelligence and support-assistant scripts.

The exact script commands for Parts A and B should be listed here using the filenames present in the `scripts/` directory.

Known commands:

```powershell
python scripts/partC_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_batch2.py
python scripts/partD_batch3.py
```

Saved models and Markdown reports are stored in their respective directories.

## 7. Important Notes

- All datasets are synthetic.
- Random seeds are fixed where applicable to support reproducibility.
- Saved model pipelines are stored in the `models/` directory.
- Reports contain the evaluation results and implementation details.
- The support assistant uses a free local embedding model and a deterministic fallback for responses.
- This project is an academic prototype and is not intended for real-world production deployment.

## 8. Conclusion

The Zomato Order Intelligence Platform demonstrates how machine learning and retrieval-based systems can be combined to address multiple food-delivery business problems. The project covers data preparation, predictive modelling, customer analytics, recommendation, and guarded support assistance within a single Python repository.
