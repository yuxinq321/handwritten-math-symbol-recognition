import os

# Set the environment variable before importing Kaggle API
os.environ['KAGGLE_CONFIG_DIR'] = r'C:\Users\10952\PycharmProjects\pythonProject\.kaggle'

from kaggle.api.kaggle_api_extended import KaggleApi

# Initialize and authenticate the Kaggle API
api = KaggleApi()
api.authenticate()

# Define the dataset identifier and download path
dataset = 'xainano/handwrittenmathsymbols'
download_path = 'datasets/handwritten_math_symbols'  # Specify your desired download directory

# Create the directory if it doesn't exist
if not os.path.exists(download_path):
    os.makedirs(download_path)

# Download and unzip the dataset
api.dataset_download_files(dataset, path=download_path, unzip=True)

print("Dataset downloaded and unzipped successfully.")
