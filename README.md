# Personal Finance AI Tracker

## What It Does
Personal Finance AI Tracker is a Streamlit app that lets users upload transaction CSV files, automatically categorize expenses, view spending insights, and download categorized data.

## Features
- Upload transaction CSV files
- Clean and process transaction data
- Auto-categorize transactions using rules
- Optional ML categorization using TF-IDF and Logistic Regression
- View income, expenses, and savings
- Visual dashboards for category-wise and monthly spending
- Spending insights
- Download categorized CSV

## Tech Stack
- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn

## How It Works
1. User uploads a CSV file.
2. The app cleans the transaction data.
3. Transactions are categorized using rules or a simple ML model.
4. The dashboard displays summaries and charts.
5. The user can download the categorized transactions.

## How To Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py