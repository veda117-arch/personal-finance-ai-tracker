import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.title("Personal Finance AI Tracker")

def categorize_transaction(description):
    text = description.lower()

    if any(word in text for word in ["salary", "freelance", "payment"]):
        return "Income"
    elif any(word in text for word in ["swiggy", "zomato", "canteen", "coffee"]):
        return "Food"
    elif any(word in text for word in ["uber", "ola", "metro", "petrol"]):
        return "Transport"
    elif any(word in text for word in ["amazon", "flipkart", "myntra"]):
        return "Shopping"
    elif any(word in text for word in ["rent"]):
        return "Rent"
    elif any(word in text for word in ["netflix", "movie", "spotify", "prime"]):
        return "Entertainment"
    elif any(word in text for word in ["electricity", "mobile", "recharge", "bill"]):
        return "Utilities"
    elif any(word in text for word in ["pharmacy", "medicine", "doctor"]):
        return "Healthcare"
    elif any(word in text for word in ["book", "college", "course"]):
        return "Education"
    elif any(word in text for word in ["gym"]):
        return "Fitness"
    elif any(word in text for word in ["mutual fund", "sip", "investment"]):
        return "Investment"
    elif any(word in text for word in ["grocery", "store"]):
        return "Groceries"
    else:
        return "Other"

uploaded_file = st.file_uploader("Upload your transactions CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("sample_transactions.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
df = df.dropna(subset=["date", "description", "amount"])

df["income"] = df["amount"].apply(lambda x: x if x > 0 else 0)
df["expense"] = df["amount"].apply(lambda x: abs(x) if x < 0 else 0)

use_ml = st.checkbox("Use ML categorization")

if use_ml:
    training_df = pd.read_csv("training_data.csv")

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression())
    ])

    model.fit(training_df["description"], training_df["category"])
    df["category"] = model.predict(df["description"])
else:
    df["category"] = df["description"].apply(categorize_transaction)

st.subheader("Summary")

total_income = df["income"].sum()
total_expense = df["expense"].sum()
savings = total_income - total_expense

col1, col2, col3 = st.columns(3)

col1.metric("Total Income", f"₹{total_income:,.0f}")
col2.metric("Total Expenses", f"₹{total_expense:,.0f}")
col3.metric("Savings", f"₹{savings:,.0f}")

st.subheader("Transactions")
st.dataframe(df)
st.subheader("Spending by Category")

expense_df = df[df["expense"] > 0]

category_spending = expense_df.groupby("category")["expense"].sum().reset_index()

fig1 = px.pie(
    category_spending,
    names="category",
    values="expense",
    title="Category-wise Spending"
)

st.plotly_chart(fig1, use_container_width=True)

st.subheader("Monthly Spending")

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly_spending = df.groupby("month")["expense"].sum().reset_index()

fig2 = px.bar(
    monthly_spending,
    x="month",
    y="expense",
    title="Monthly Expenses"
)

st.plotly_chart(fig2, use_container_width=True)
st.subheader("Spending Insights")

if not category_spending.empty:
    top_category = category_spending.sort_values("expense", ascending=False).iloc[0]

    st.write(f"Highest spending category: {top_category['category']}")
    st.write(f"Amount spent on highest category: ₹{top_category['expense']:,.0f}")

if total_income > 0:
    savings_rate = (savings / total_income) * 100
    st.write(f"Savings rate: {savings_rate:.1f}%")

if total_expense > total_income:
    st.warning("You spent more than your income.")
else:
    st.success("Your income is higher than your expenses.")
st.subheader("Download")

csv = df.to_csv(index=False)

st.download_button(
    label="Download Categorized CSV",
    data=csv,
    file_name="categorized_transactions.csv",
    mime="text/csv"
)