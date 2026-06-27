import pandas as pd

# Load the dataset
data_path = "expected_ctc (3).csv"
data = pd.read_csv(data_path)

# Display basic information about the dataset
print("Dataset Information:")
data.info()

# Display the first few rows of the dataset
print("\nFirst 5 rows:")
print(data.head())

# Check for missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Display basic statistics of the dataset
print("\nDataset Statistics:")
print(data.describe())