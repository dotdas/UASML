import os
import pandas as pd

def ingest_data():
    container_input = "/opt/ml/processing/input"
    container_output = "/opt/ml/processing/ingested"

    if os.path.exists(container_input):
        input_dir = container_input
        output_dir = container_output
    else:
        input_dir = "/home/ec2-user/SageMaker/credit_deployment"
        output_dir = "/home/ec2-user/SageMaker/credit_deployment/ingested"

    os.makedirs(output_dir, exist_ok=True)

    input_file = os.path.join(input_dir, "data_C.csv")
    print(f"Looking for file at: {input_file}")

    if os.path.exists(input_file):
        df = pd.read_csv(input_file, index_col=0)
        output_file = os.path.join(output_dir, "data_C.csv")
        df.to_csv(output_file, index=False)
        print(f"Success: Ingested data saved to {output_file}")
    else:
        print(f"Error: {input_file} not found!")
        print(f"Container sees these files in {input_dir}: {os.listdir(input_dir)}")

if __name__ == "__main__":
    ingest_data()
