import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSIFICATION_TARGET = "Credit_Score"
DROP_COLS             = ["ID", "Customer_ID", "Name", "SSN", "Type_of_Loan"]

DIRTY_NUMERIC = [
    "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance"
]

def _to_number(series):
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True).replace("", None)
    return pd.to_numeric(cleaned, errors="coerce")

def _history_to_months(value):
    if pd.isna(value):
        return None
    found = re.findall(r"\d+", str(value))
    if len(found) >= 2:
        return int(found[0]) * 12 + int(found[1])
    if len(found) == 1:
        return int(found[0]) * 12
    return None

def _clean(df):
    for col in DIRTY_NUMERIC:
        df[col] = _to_number(df[col])

    df["Credit_History_Months"] = df["Credit_History_Age"].apply(_history_to_months)
    df = df.drop(columns=["Credit_History_Age"])

    df["Occupation"]        = df["Occupation"].replace("_______", None)
    df["Credit_Mix"]        = df["Credit_Mix"].replace("_", None)
    df["Payment_Behaviour"] = df["Payment_Behaviour"].replace("!@9#%8", None)
    return df

if __name__ == "__main__":
    if os.environ.get("SM_CHANNEL_INPUT") or os.path.exists("/opt/ml/processing"):
        input_dir = "/opt/ml/processing/ingested"
        out_train = "/opt/ml/processing/train"
        out_test = "/opt/ml/processing/test"
    else:
        input_dir = "/home/ec2-user/SageMaker/credit_deployment/ingested"
        out_train = "/home/ec2-user/SageMaker/credit_deployment/train"
        out_test = "/home/ec2-user/SageMaker/credit_deployment/test"

    os.makedirs(out_train, exist_ok=True)
    os.makedirs(out_test, exist_ok=True)

    input_file = os.path.join(input_dir, "data_C.csv")

    if os.path.exists(input_file):
        df = pd.read_csv(input_file)

        df = _clean(df)
        df = df.drop(columns=DROP_COLS, errors="ignore")

        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=21, stratify=df[CLASSIFICATION_TARGET]
        )

        train_df.to_csv(os.path.join(out_train, "train.csv"), index=False)
        test_df.to_csv(os.path.join(out_test, "test.csv"), index=False)
        print("Preprocessing complete.")
    else:
        print(f"Error: {input_file} not found!")
