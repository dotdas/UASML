import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

CAT_FEAT = ['Month', 'Occupation', 'Credit_Mix', 'Payment_of_Min_Amount', 'Payment_Behaviour']
CLASSIFICATION_TARGET = "Credit_Score"


def build_preprocessor(num_feat):
    numeric_preprocess = Pipeline([
        ('num_imputer', SimpleImputer(strategy='median')),
        ('num_scaler', StandardScaler())
    ])

    categorical_preprocess = Pipeline([
        ('cat_imputer', SimpleImputer(strategy='most_frequent')),
        ('cat_encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    return ColumnTransformer(
        transformers=[
            ('numPreprocess', numeric_preprocess, num_feat),
            ('catPreprocess', categorical_preprocess, CAT_FEAT)
        ],
        remainder='drop'
    )


if __name__ == "__main__":
    train_dir = os.environ.get("SM_CHANNEL_TRAIN", "/home/ec2-user/SageMaker/credit_deployment/train")
    model_dir = os.environ.get("SM_MODEL_DIR", "/home/ec2-user/SageMaker/credit_deployment/model")

    os.makedirs(model_dir, exist_ok=True)
    train_file = os.path.join(train_dir, "train.csv")

    if os.path.exists(train_file):
        df = pd.read_csv(train_file)
        X_train = df.drop(columns=[CLASSIFICATION_TARGET])
        y_train = df[CLASSIFICATION_TARGET]

        num_feat = [c for c in X_train.columns if c not in CAT_FEAT]
        preprocessor = build_preprocessor(num_feat)

        clf_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', RandomForestClassifier(
                n_estimators=150, max_depth=18, min_samples_leaf=5, random_state=21))
        ])

        clf_pipeline.fit(X_train, y_train)
        joblib.dump(clf_pipeline, os.path.join(model_dir, 'model_credit.joblib'))
        print("Training complete.")
    else:
        print(f"Error: {train_file} not found!")
