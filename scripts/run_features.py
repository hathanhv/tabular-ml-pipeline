"""
Script chạy Pipeline Tạo Đặc Trưng (Feature Engineering)
======================================================
Sử dụng: python scripts/run_features.py
"""

import sys
from pathlib import Path
import os

# Thêm thư mục gốc vào path để import được src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.features.pipeline import run_pipeline
from src.utils import get_logger

logger = get_logger(__name__)


def main():
    """Hàm thực thi chính."""
    
    logger.info("KHỞI ĐỘNG PIPELINE TẠO ĐẶC TRƯNG")
    
    # 1. Tải cấu hình
    logger.info("Đang tải cấu hình...")
    base_config = load_config("configs/base.yaml")
    
    # Tải cấu hình feature engineering
    try:
        feature_config = load_config("configs/feature_engineering.yaml")
    except FileNotFoundError:
        logger.warning("Không tìm thấy cấu hình feature engineering, sử dụng mặc định.")
        feature_config = {}
    
    # Review cấu hình nhanh
    logger.info(f"Thiết lập hiện tại:")
    logger.info(f"   -> Mục tiêu: {base_config['columns']['target_col']}")
    
    agg_enabled = feature_config.get('feature_engineering', {}).get('aggregation', {}).get('enabled', False)
    logger.info(f"   -> Aggregation: {'Bật' if agg_enabled else 'Tắt'}")
    
    # Kiểm tra Person 1 đã làm xong chưa
    column_info_path = base_config['paths']['column_info']
    if not Path(column_info_path).exists():
        logger.error(f"LỖI: Không tìm thấy thông tin cột tại {column_info_path}")
        logger.error("Đã hoàn thành việc làm sạch dữ liệu chưa?")
        logger.error("Hãy chạy: python scripts/run_cleaning.py")
        sys.exit(1)
    
    logger.info("Đã tìm thấy dữ liệu đầu ra.")
    
    # 2. Chạy pipeline
    logger.info("Đang chạy pipeline tạo đặc trưng...")
    train_features, test_features = run_pipeline(base_config, feature_config)
    
    # Thông báo thành công
    logger.info("THÀNH CÔNG!")
    logger.info("Đặc trưng đã được lưu tại:")
    logger.info(f"   - {base_config['paths']['features_train']}")
    logger.info(f"   - {base_config['paths']['features_test']}")
    logger.info(f"   - {base_config['paths']['feature_info']}")
    logger.info("Sẵn sàng chuyển giao cho Modeling!")
    
    # Các bước tiếp theo
    logger.info("CÁC BƯỚC TIẾP THEO:")
    logger.info("   1. Kiểm tra feature_info.json")
    logger.info("   2. So sánh số lượng đặc trưng so với ban đầu")
    logger.info("   3. Thông báo cho Modeling")
    logger.info("   4. Tùy chọn: Khám phá đặc trưng trong notebook")
    
    # Tổng kết nhanh
    logger.info("Tổng kết nhanh:")
    logger.info(f"   -> Train shape: {train_features.shape}")
    logger.info(f"   -> Test shape: {test_features.shape}")
    # Trừ 1 cho cột target
    n_feats = train_features.shape[1] - 1 if base_config['columns']['target_col'] in train_features.columns else train_features.shape[1]
    logger.info(f"   -> Tổng số đặc trưng: {n_feats}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"LỖI: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
