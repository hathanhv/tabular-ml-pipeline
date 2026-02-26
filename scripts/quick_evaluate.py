"""
Quick Evaluation - Đánh Giá Nhanh Models
=========================================
Script đơn giản để đánh giá nhanh các models đã train.
"""

import sys
from pathlib import Path

# Add root to path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

import numpy as np

from scripts.run_evaluate import ModelEvaluator
from src.utils import get_logger

logger = get_logger(__name__)


def main():
    """Quick evaluation - no SHAP, just metrics and plots."""
    
    print("\n" + "⚡" * 30)
    print("QUICK MODEL EVALUATION")
    print("⚡" * 30 + "\n")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load data (with holdout split to match OOF predictions)
    print("📊 Loading training data...")
    X_train, y_train, feature_names = evaluator.load_training_data(use_holdout_split=True)
    
    # Get available models
    models = evaluator.get_available_models()
    print(f"\n✅ Found {len(models)} models: {', '.join(models)}\n")
    
    # Quick evaluation (no SHAP)
    all_metrics = {}
    
    for model_name in models:
        print(f"⏳ Evaluating {model_name}...")
        
        # Load OOF predictions
        oof_preds = evaluator.load_oof_predictions(model_name)
        if oof_preds is None:
            continue
        
        # Get predictions
        if len(oof_preds.shape) == 2:
            y_pred_proba = oof_preds[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
        elif oof_preds.max() <= 1.0 and oof_preds.min() >= 0.0 and len(np.unique(oof_preds)) > 10:
            # 1D probabilities
            y_pred_proba = oof_preds
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred = oof_preds.astype(int)
            y_pred_proba = None
        
        # Calculate metrics
        from src.evaluation.metrics import calculate_metrics
        metrics = calculate_metrics(y_train, y_pred, y_pred_proba)
        all_metrics[model_name] = metrics
        
        # Print metrics
        acc = metrics.get('accuracy', 0)
        f1 = metrics.get('f1_score', 0)
        auc = metrics.get('roc_auc', 0)
        print(f"   Accuracy: {acc:.4f} | F1: {f1:.4f}" + (f" | AUC: {auc:.4f}" if auc > 0 else ""))
    
    # Compare models
    if all_metrics:
        print("\n" + "="*60)
        print("📊 MODEL COMPARISON")
        print("="*60)
        
        from src.evaluation.metrics import compare_models
        comparison_df = compare_models(all_metrics, primary_metric='accuracy')
        
        # Select columns that exist
        available_cols = ['accuracy', 'f1_score', 'rank']
        if 'roc_auc' in comparison_df.columns:
            available_cols.insert(2, 'roc_auc')
        
        print("\n", comparison_df[available_cols].to_string())
        
        print("\n🏆 Best model:", comparison_df.index[0])
        print(f"   Accuracy: {comparison_df.iloc[0]['accuracy']:.4f}")
        print(f"   F1 Score: {comparison_df.iloc[0]['f1_score']:.4f}")
        
    print("\n" + "✅" * 30)
    print("QUICK EVALUATION DONE!")
    print("✅" * 30)
    print("\n💡 For full evaluation with plots and SHAP:")
    print("   python scripts/run_evaluate.py\n")


if __name__ == "__main__":
    main()
