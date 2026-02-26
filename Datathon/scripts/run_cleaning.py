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
    print("PIPELINE LÀM SẠCH DỮ LIỆU")
    print("="*60)
    
    # Bước 1: Tải cấu hình
    print("\n[1] Đang tải cấu hình...")
    config = load_config("configs/base.yaml")
    
    if not config:
        print("[LOI] Không thể tiếp tục do thiếu cấu hình.")
        return
    
    # Cập nhật cấu hình nhanh (Bỏ chú thích và sửa lại khi có dữ liệu thật)
    # config = update_config_for_competition(
    #     config,
    #     target_col='churn',           # THAY TÊN CỘT MỤC TIÊU Ở ĐÂY
    #     id_cols=['customer_id'],      # THAY DANH SÁCH ID Ở ĐÂY
    #     time_col='date',              # THAY CỘT THỜI GIAN HOẶC ĐỂ None
    #     metric='auc'                  # THAY CHỈ SỐ ĐÁNH GIÁ (AUC, F1...)
    # )
    
    print(f"\nThiết lập hiện tại:")
    print(f"   ---> Mục tiêu: {config['columns']['target_col']}")
    print(f"   ---> ID: {config['columns']['id_cols']}")
    print(f"   ---> Thời gian: {config['columns']['time_col']}")
    print(f"   ---> Chỉ số: {config['task']['metric']}")
    
    # Bước 2: Chạy pipeline
    print("\n[2] Đang thực hiện quy trình làm sạch dữ liệu...")
    train_clean, test_clean = run_pipeline(config)
    
    # Thông báo thành công
    print("\n" + "="*60)
    print("[OK] THÀNH CÔNG!")
    print("="*60)
    print("Dữ liệu sạch đã được lưu tại:")
    print("   - data/processed/train_clean.parquet")
    print("   - data/processed/test_clean.parquet")
    print("   - data/processed/column_info.json")
    print("\n[Xong] Đã sẵn sàng để chuyển cho Nhóm 2 (Đặc trưng)!")
    print("="*60)
    
    # Các bước tiếp theo
    print("\nLƯU Ý CÁC BƯỚC TIẾP THEO:")
    print("   1. Xem báo cáo kiểm định tại: outputs/reports/")
    print("   2. Kiểm tra file column_info.json xem có gì bất thường không")
    print("   3. Thông báo cho người phụ trách Feature Engineering")
    print("   4. Có thể bắt đầu khám phá dữ liệu (EDA) tại notebooks/01_eda.ipynb\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[LOI] Đã xảy ra lỗi: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
