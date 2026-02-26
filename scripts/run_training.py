"""
Script Chạy Huấn Luyện Mô Hình
===============================
Mục đích: Entry point để chạy toàn bộ pipeline huấn luyện.
"""

import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from src.models.trainer import ModelTrainer


def main():
    """Chạy training pipeline."""
    # Khởi tạo trainer
    trainer = ModelTrainer(base_config_path="configs/base.yaml")
    
    # Chạy pipeline
    trainer.run()


if __name__ == "__main__":
    main()