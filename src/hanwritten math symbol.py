import os
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

# Initialize and authenticate the Kaggle API
api = KaggleApi()
api.authenticate()

# Define the dataset identifier and download path
dataset = 'xainano/handwrittenmathsymbols'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
download_path = PROJECT_ROOT / "datasets" / "handwritten_math_symbols"

# Create the directory if it doesn't exist
if not os.path.exists(download_path):
    os.makedirs(download_path)

# Download and unzip the dataset
api.dataset_download_files(dataset, path=download_path, unzip=True)

print("Dataset downloaded and unzipped successfully.")
