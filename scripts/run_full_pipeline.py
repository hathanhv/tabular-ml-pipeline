import sys
import os
from pathlib import Path

# Thêm thư mục gốc vào path để import được src
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.pipeline import run_data_pipeline
from src.features.pipeline import run_feature_pipeline
from src.models.trainer import train_model

def main():
    print("\n" + "="*60)
    print("RUNNING FULL DATATHON PIPELINE")
    print("="*60)
    
    print("\n[1] Data Cleaning...")
    run_data_pipeline()
    
    print("\n[2] Feature Engineering...")
    run_feature_pipeline()
    
    print("\n[3] Model Training...")
    train_model()
    
    print("\n" + "="*60)
    print("[OK] FULL PIPELINE COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    main()
