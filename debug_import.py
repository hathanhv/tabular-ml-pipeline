import sys
import os
from pathlib import Path

# Add project root to path
root = Path(os.getcwd())
sys.path.insert(0, str(root))

try:
    import src.models.trainer as trainer_module
    print("Imported src.models.trainer successfully")
    print(f"File: {trainer_module.__file__}")
    print("Attributes:", dir(trainer_module))
    if hasattr(trainer_module, 'train_model'):
        print("Found train_model!")
    else:
        print("train_model NOT found!")
except Exception as e:
    print(f"Error importing: {e}")
