"""
Streamlit UI for the Credit Score classifier hosted on SageMaker.

Reads endpoint name and region from environment variables.
boto3 picks up AWS credentials from:
  - the EC2 instance profile (when running on EC2 with LabInstanceProfile), OR
  - ~/.aws/credentials (when running locally)
"""

import json
import os

import boto3
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError


ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "credit-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")


@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def invoke_endpoint(record: dict) -> dict:
    runtime = get_runtime_client()
    payload = {"instances": [record]}
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read().decode("utf-8"))


st.title("Credit Score Classifier")
st.write("Enter the customer data below to predict the credit score via SageMaker.")

# 1. Setup User Inputs
month = st.selectbox("Month", ["January", "February", "March", "April",
                               "May", "June", "July", "August"])
age = st.number_input("Age", 18, 100, 35)
occupation = st.selectbox("Occupation", ["Journalist", "Teacher", "Developer",
                                         "Architect", "Doctor", "Accountant",
                                         "Engineer", "Lawyer", "Scientist"])
annual_income = st.number_input("Annual Income", 0.0, 1000000.0, 20000.0)
monthly_salary = st.number_input("Monthly Inhand Salary", 0.0, 100000.0, 1600.0)
num_bank = st.number_input("Num Bank Accounts", 0, 20, 5)
num_card = st.number_input("Num Credit Card", 0, 20, 5)
interest = st.number_input("Interest Rate", 0, 50, 15)
num_loan = st.number_input("Num of Loan", 0, 20, 3)
delay = st.number_input("Delay from due date", 0, 100, 20)
num_delayed = st.number_input("Num of Delayed Payment", 0, 50, 10)
changed_limit = st.number_input("Changed Credit Limit", 0.0, 50.0, 10.0)
num_inquiries = st.number_input("Num Credit Inquiries", 0.0, 50.0, 5.0)
credit_mix = st.selectbox("Credit Mix", ["Good", "Standard", "Bad"])
outstanding = st.number_input("Outstanding Debt", 0.0, 100000.0, 1000.0)
util_ratio = st.number_input("Credit Utilization Ratio", 0.0, 100.0, 30.0)
payment_min = st.selectbox("Payment of Min Amount", ["Yes", "No", "NM"])
emi = st.number_input("Total EMI per month", 0.0, 100000.0, 50.0)
invested = st.number_input("Amount invested monthly", 0.0, 100000.0, 90.0)
behaviour = st.selectbox("Payment Behaviour", [
    "High_spent_Small_value_payments", "Low_spent_Medium_value_payments",
    "Low_spent_Large_value_payments", "Low_spent_Small_value_payments",
    "High_spent_Medium_value_payments", "High_spent_Large_value_payments"])
history_years = st.number_input("Credit History (years)", 0, 50, 9)
history_months = st.number_input("Credit History (extra months)", 0, 11, 8)

if st.button("Predict", type="primary"):
    record = {
        "Month": month, "Age": int(age), "Occupation": occupation,
        "Annual_Income": annual_income, "Monthly_Inhand_Salary": monthly_salary,
        "Num_Bank_Accounts": int(num_bank), "Num_Credit_Card": int(num_card),
        "Interest_Rate": int(interest), "Num_of_Loan": int(num_loan),
        "Delay_from_due_date": int(delay), "Num_of_Delayed_Payment": int(num_delayed),
        "Changed_Credit_Limit": changed_limit, "Num_Credit_Inquiries": num_inquiries,
        "Credit_Mix": credit_mix, "Outstanding_Debt": outstanding,
        "Credit_Utilization_Ratio": util_ratio, "Payment_of_Min_Amount": payment_min,
        "Total_EMI_per_month": emi, "Amount_invested_monthly": invested,
        "Payment_Behaviour": behaviour, "Monthly_Balance": monthly_salary - emi,
        "Credit_History_Months": int(history_years) * 12 + int(history_months),
    }
    try:
        result = invoke_endpoint(record)
    except NoCredentialsError:
        st.error(
            "No AWS credentials found. If running on EC2, attach LabInstanceProfile. "
            "If running locally, configure ~/.aws/credentials."
        )
    except ClientError as e:
        st.error(f"AWS error: {e.response['Error'].get('Message', str(e))}")
    else:
        label = result["labels"][0]
        st.success(f"Predicted credit score: **{label}**")
