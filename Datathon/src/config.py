"""
Bộ Tải Cấu Hình (Configuration Loader)
=====================================
Mục đích: Tải và quản lý cấu hình từ các tệp YAML.
"""

import yaml
import os
from pathlib import Path
from typing import Dict


def load_config(config_path: str = "configs/base.yaml") -> Dict:
    """
    Tải cấu hình từ tệp YAML.
    
    Args:
        config_path: Đường dẫn tới tệp cấu hình
        
    Returns:
        Từ điển chứa các tham số cấu hình
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Fallback to local path if not found (for different working directories)
        config_file = Path(os.getcwd()) / config_path
        if not config_file.exists():
            print(f"[LOI] Không tìm thấy tệp cấu hình tại: {config_path}")
            # Trả về từ điển trống thay vì raise error để pipeline có thể handle
            return {}
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"[OK] Đã tải cấu hình từ: {config_path}")
    return config


def update_config_for_competition(config: Dict, 
                                   target_col: str = None,
                                   id_cols: list = None,
                                   time_col: str = None,
                                   metric: str = None) -> Dict:
    """
    Cập nhật nhanh cấu hình cho ngày thi đấu.
    
    Args:
        config: Cấu hình gốc
        target_col: Tên cột mục tiêu
        id_cols: Danh sách các cột ID
        time_col: Tên cột thời gian (nếu có)
        metric: Chỉ số đánh giá của cuộc thi
        
    Returns:
        Cấu hình đã được cập nhật
    """
    if target_col:
        config['columns']['target_col'] = target_col
    
    if id_cols:
        config['columns']['id_cols'] = id_cols
    
    if time_col:
        config['columns']['time_col'] = time_col
    
    if metric:
        config['task']['metric'] = metric
    
    return config


# Tải cấu hình mặc định để sử dụng toàn cục
BASE_CONFIG = load_config()


if __name__ == "__main__":
    # Kiểm tra thử việc tải
    config = load_config()
    if config:
        print("\n[THANH CONG] Cấu hình mẫu:")
        print(f"   ---> Cột mục tiêu (Target): {config.get('columns', {}).get('target_col')}")
        print(f"   ---> Loại bài toán (Task): {config.get('task', {}).get('type')}")
