import joblib
import pandas as pd
import os
import json
from sklearn.metrics import accuracy_score, f1_score

CLASSIFICATION_TARGET = "Credit_Score"

if __name__ == "__main__":
    if os.environ.get("SM_CHANNEL_TEST") or os.path.exists("/opt/ml/processing"):
        model_path = "/opt/ml/processing/model/model_credit.joblib"
        test_path = "/opt/ml/processing/test/test.csv"
        output_dir = "/opt/ml/processing/evaluation"
    else:
        model_path = "/home/ec2-user/SageMaker/credit_deployment/model/model_credit.joblib"
        test_path = "/home/ec2-user/SageMaker/credit_deployment/test/test.csv"
        output_dir = "/home/ec2-user/SageMaker/credit_deployment/eval"

    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(model_path) and os.path.exists(test_path):
        model = joblib.load(model_path)
        test_df = pd.read_csv(test_path)

        X_test = test_df.drop(columns=[CLASSIFICATION_TARGET])
        y_test = test_df[CLASSIFICATION_TARGET]

        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="macro")

        report_dict = {
            "multiclass_classification_metrics": {
                "accuracy": {
                    "value": acc,
                    "standard_deviation": "NaN"},
                "f1_score": {
                    "value": f1,
                    "standard_deviation": "NaN"}},}

        output_file_path = os.path.join(output_dir, "evaluation.json")
        with open(output_file_path, "w") as f:
            json.dump(report_dict, f)

        print(f"Evaluation complete. Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
        print(f"Report saved to: {output_file_path}")
    else:
        print("Error: Missing files for evaluation.")
        if not os.path.exists(model_path): print(f"Missing model at: {model_path}")
        if not os.path.exists(test_path): print(f"Missing test data at: {test_path}")
