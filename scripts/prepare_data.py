import pandas as pd
import os
from pathlib import Path

def convert_and_split():
    input_file = "data/raw/Dry_Eye_Dataset.xlsx"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found")
        return

    print(f"Reading {input_file}...")
    try:
        df = pd.read_excel(input_file)
    except Exception as e:
        print(f"Error reading Excel: {e}")
        # Try to check if openpyxl is missing
        return

    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Simple split: 80% train, 20% test for testing purposes
    train_df = df.sample(frac=0.8, random_state=42)
    test_df = df.drop(train_df.index)
    
    # Drop target from test
    target_col = "Dry Eye Disease"
    if target_col in test_df.columns:
        test_df = test_df.drop(columns=[target_col])
    
    train_path = "data/raw/train.csv"
    test_path = "data/raw/test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Saved {train_path} ({train_df.shape})")
    print(f"Saved {test_path} ({test_df.shape})")

if __name__ == "__main__":
    convert_and_split()
