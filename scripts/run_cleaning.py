"""
Chạy Pipeline Làm Sạch Dữ Liệu
==============================
Sử dụng: python scripts/run_cleaning.py

Script này thực thi toàn bộ quy trình làm sạch dữ liệu.
"""

import sys
import os
from pathlib import Path

# Thêm thư mục gốc vào sys.path để import được src
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import load_config, update_config_for_competition
from src.data.pipeline import run_pipeline


def main():
    """Hàm thực thi chính."""
    
    print("\n" + "="*60)
    print("DATA CLEANING PIPELINE")
    print("="*60)
    
    # Step 1: Loading configuration
    print("\n[1] Loading configuration...")
    config = load_config("configs/base.yaml")
    
    if not config:
        print("[ERROR] Cannot continue due to missing configuration.")
        return
    
    # Cập nhật cấu hình nhanh (Bỏ chú thích và sửa lại khi có dữ liệu thật)
    # config = update_config_for_competition(
    #     config,
    #     target_col='churn',           # THAY TÊN CỘT MỤC TIÊU Ở ĐÂY
    #     id_cols=['customer_id'],      # THAY DANH SÁCH ID Ở ĐÂY
    #     time_col='date',              # THAY CỘT THỜI GIAN HOẶC ĐỂ None
    #     metric='auc'                  # THAY CHỈ SỐ ĐÁNH GIÁ (AUC, F1...)
    # )
    
    print(f"\nCurrent settings:")
    print(f"   ---> Target: {config['columns']['target_col']}")
    print(f"   ---> ID: {config['columns']['id_cols']}")
    print(f"   ---> Time: {config['columns']['time_col']}")
    print(f"   ---> Metric: {config['task']['metric']}")
    
    # Step 2: Running pipeline
    print("\n[2] Performing data cleaning process...")
    train_clean, test_clean = run_pipeline(config)
    
    # Thông báo thành công
    print("\n" + "="*60)
    print("[OK] SUCCESS!")
    print("="*60)
    print("Cleaned data saved at:")
    print("   - data/processed/train_clean.parquet")
    print("   - data/processed/test_clean.parquet")
    print("   - data/processed/column_info.json")
    print("\n[Done] Ready for Person 2 (Features)!")
    print("="*60)
    
    # Các bước tiếp theo
    print("\nNEXT STEPS:")
    print("   1. Check validation report at: outputs/reports/")
    print("   2. Check column_info.json for anything unusual")
    print("   3. Notify Feature Engineering lead")
    print("   4. Start EDA at notebooks/01_eda.ipynb\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
