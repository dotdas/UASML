"""
SageMaker Pipeline untuk Credit Score (soal 2a).
Merangkai proses yang sama seperti lokal: ingestion -> preprocessing -> train -> evaluation.

Jalankan dari SageMaker Notebook / Studio yang sudah punya role:
    python pipeline.py
"""

import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput

REGION = "us-east-1"
FRAMEWORK_VERSION = "1.2-1"

boto3.setup_default_session(region_name=REGION)
sm_session = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = sm_session.default_bucket()
prefix = "credit-score"

# Lokasi data mentah di S3 (upload data_C.csv ke sini dulu)
RAW_INPUT = f"s3://{bucket}/{prefix}/input"

# Image sklearn yang dipakai semua ProcessingStep
image_uri = sagemaker.image_uris.retrieve("sklearn", REGION, version=FRAMEWORK_VERSION)
processor = ScriptProcessor(
    image_uri=image_uri,
    command=["python3"],
    instance_type="ml.m5.large",
    instance_count=1,
    role=role,
    sagemaker_session=sm_session,
)

# Step 1: Data Ingestion
step_ingest = ProcessingStep(
    name="DataIngestion",
    processor=processor,
    inputs=[ProcessingInput(source=RAW_INPUT, destination="/opt/ml/processing/input")],
    outputs=[ProcessingOutput(output_name="ingested", source="/opt/ml/processing/ingested")],
    code="data_ingestion.py",
)

# Step 2: Preprocessing
step_preprocess = ProcessingStep(
    name="Preprocessing",
    processor=processor,
    inputs=[ProcessingInput(
        source=step_ingest.properties.ProcessingOutputConfig.Outputs["ingested"].S3Output.S3Uri,
        destination="/opt/ml/processing/ingested")],
    outputs=[
        ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
        ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
    ],
    code="preprocessing.py",
)

# Step 3: Training
sklearn_estimator = SKLearn(
    entry_point="train.py",
    role=role,
    instance_type="ml.m5.large",
    framework_version=FRAMEWORK_VERSION,
    py_version="py3",
    sagemaker_session=sm_session,
)
step_train = TrainingStep(
    name="Training",
    estimator=sklearn_estimator,
    inputs={"train": TrainingInput(
        s3_data=step_preprocess.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri,
        content_type="text/csv")},
)

# Step 4: Evaluation
step_eval = ProcessingStep(
    name="Evaluation",
    processor=processor,
    inputs=[
        ProcessingInput(source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                        destination="/opt/ml/processing/model"),
        ProcessingInput(
            source=step_preprocess.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
            destination="/opt/ml/processing/test"),
    ],
    outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
    code="evaluation.py",
)

pipeline = Pipeline(
    name="CreditScorePipeline",
    steps=[step_ingest, step_preprocess, step_train, step_eval],
    sagemaker_session=sm_session,
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print("Pipeline started:", execution.arn)
