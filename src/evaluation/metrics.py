"""
Module Tính Toán Metrics (Metrics Calculation)
==============================================
Mục đích: Tính toán các chỉ số đánh giá mô hình (Accuracy, F1, ROC-AUC, etc.)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)

from src.utils import get_logger

logger = get_logger(__name__)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None,
    average: str = 'binary',
    pos_label: int = 1
) -> Dict[str, float]:
    """
    Tính toán tất cả các metrics cho classification.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (optional, for AUC/Log Loss)
        average: Averaging method for multi-class ('binary', 'micro', 'macro', 'weighted')
        pos_label: Label of positive class for binary classification
        
    Returns:
        Dictionary chứa các metrics
    """
    metrics = {}
    
    try:
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # Additional metrics
        metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        
        # Probability-based metrics (if available)
        if y_pred_proba is not None:
            try:
                # For binary classification
                if len(np.unique(y_true)) == 2:
                    # Nếu y_pred_proba là 2D, lấy cột thứ 2 (xác suất của class positive)
                    if len(y_pred_proba.shape) == 2:
                        proba_pos = y_pred_proba[:, 1]
                    else:
                        proba_pos = y_pred_proba
                    metrics['roc_auc'] = roc_auc_score(y_true, proba_pos)
                else:
                    # Multi-class
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_pred_proba, 
                        multi_class='ovr', 
                        average=average
                    )
                
                # Log loss
                metrics['log_loss'] = log_loss(y_true, y_pred_proba)
                
            except Exception as e:
                logger.warning(f"Could not calculate probability-based metrics: {e}")
        
        # Confusion matrix elements (for binary)
        if len(np.unique(y_true)) == 2:
            cm = confusion_matrix(y_true, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                metrics['true_negatives'] = int(tn)
                metrics['false_positives'] = int(fp)
                metrics['false_negatives'] = int(fn)
                metrics['true_positives'] = int(tp)
                
                # Specificity
                if (tn + fp) > 0:
                    metrics['specificity'] = tn / (tn + fp)
                
        logger.info(f"Calculated {len(metrics)} metrics successfully")
        
    except Exception as e:
        logger.error(f"Error calculating metrics: {e}")
        raise
    
    return metrics


def calculate_cv_metrics(
    y_true_folds: List[np.ndarray],
    y_pred_folds: List[np.ndarray],
    y_pred_proba_folds: Optional[List[np.ndarray]] = None,
    average: str = 'binary'
) -> Dict[str, Any]:
    """
    Tính metrics cho cross-validation (nhiều folds).
    
    Args:
        y_true_folds: List of ground truth labels cho mỗi fold
        y_pred_folds: List of predictions cho mỗi fold
        y_pred_proba_folds: List of prediction probabilities cho mỗi fold (optional)
        average: Averaging method for multi-class
        
    Returns:
        Dictionary chứa mean, std và scores cho mỗi fold
    """
    fold_metrics = []
    
    for i, (y_true, y_pred) in enumerate(zip(y_true_folds, y_pred_folds)):
        y_proba = y_pred_proba_folds[i] if y_pred_proba_folds else None
        metrics = calculate_metrics(y_true, y_pred, y_proba, average=average)
        fold_metrics.append(metrics)
    
    # Aggregate metrics across folds
    cv_results = {}
    metric_names = fold_metrics[0].keys()
    
    for metric_name in metric_names:
        scores = [fold[metric_name] for fold in fold_metrics]
        cv_results[metric_name] = {
            'scores': scores,
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores)
        }
    
    logger.info(f"Calculated CV metrics for {len(fold_metrics)} folds")
    return cv_results


def compare_models(
    model_metrics: Dict[str, Dict[str, float]],
    primary_metric: str = 'accuracy'
) -> pd.DataFrame:
    """
    So sánh nhiều models dựa trên metrics.
    
    Args:
        model_metrics: Dictionary {model_name: {metric: value}}
        primary_metric: Metric chính để sắp xếp
        
    Returns:
        DataFrame chứa comparison results
    """
    df = pd.DataFrame(model_metrics).T
    
    # Sort by primary metric
    if primary_metric in df.columns:
        df = df.sort_values(primary_metric, ascending=False)
    
    # Add ranking column
    if primary_metric in df.columns:
        df['rank'] = df[primary_metric].rank(ascending=False).astype(int)
    
    logger.info(f"Compared {len(model_metrics)} models")
    return df


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None,
    output_dict: bool = True
) -> Dict:
    """
    Tạo classification report chi tiết.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        target_names: Names of target classes
        output_dict: Return as dictionary (True) or string (False)
        
    Returns:
        Classification report
    """
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=target_names,
        output_dict=output_dict,
        zero_division=0
    )
    
    logger.info("Generated classification report")
    return report


def print_metrics_summary(
    metrics: Dict[str, float],
    title: str = "Model Metrics"
) -> None:
    """
    In tóm tắt metrics ra console (formatted).
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the summary
    """
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    
    # Group metrics by type
    basic_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    prob_metrics = ['roc_auc', 'log_loss']
    other_metrics = ['mcc', 'kappa', 'specificity']
    
    # Print basic metrics
    print("\n📊 Basic Metrics:")
    for metric in basic_metrics:
        if metric in metrics:
            print(f"   {metric:15s}: {metrics[metric]:.4f}")
    
    # Print probability-based metrics
    if any(m in metrics for m in prob_metrics):
        print("\n📈 Probability-based Metrics:")
        for metric in prob_metrics:
            if metric in metrics:
                print(f"   {metric:15s}: {metrics[metric]:.4f}")
    
    # Print other metrics
    if any(m in metrics for m in other_metrics):
        print("\n📉 Other Metrics:")
        for metric in other_metrics:
            if metric in metrics:
                print(f"   {metric:15s}: {metrics[metric]:.4f}")
    
    # Print confusion matrix values if available
    if 'true_positives' in metrics:
        print("\n🔢 Confusion Matrix:")
        print(f"   True Positives : {metrics.get('true_positives', 0)}")
        print(f"   False Positives: {metrics.get('false_positives', 0)}")
        print(f"   True Negatives : {metrics.get('true_negatives', 0)}")
        print(f"   False Negatives: {metrics.get('false_negatives', 0)}")
    
    print("=" * 60 + "\n")


def save_metrics_report(
    metrics: Dict[str, Any],
    output_path: str,
    model_name: str = "model",
    additional_info: Optional[Dict] = None
) -> None:
    """
    Lưu metrics report ra file JSON.
    
    Args:
        metrics: Dictionary of metrics
        output_path: Path to save the report
        model_name: Name of the model
        additional_info: Additional information to include
    """
    report = {
        'model_name': model_name,
        'metrics': metrics,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    if additional_info:
        report.update(additional_info)
    
    # Create directory if not exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved metrics report to: {output_path}")


def calculate_oof_metrics(
    oof_predictions: np.ndarray,
    y_train: np.ndarray,
    oof_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Tính metrics cho out-of-fold predictions.
    
    Args:
        oof_predictions: Out-of-fold predictions
        y_train: Training labels
        oof_proba: Out-of-fold probabilities (optional)
        
    Returns:
        Dictionary of OOF metrics
    """
    logger.info("Calculating OOF metrics...")
    metrics = calculate_metrics(y_train, oof_predictions, oof_proba)
    
    print_metrics_summary(metrics, title="Out-of-Fold Metrics")
    
    return metrics


def get_best_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Tìm threshold tối ưu cho binary classification.
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities (for positive class)
        metric: Metric to optimize ('f1', 'accuracy', 'precision', 'recall')
        
    Returns:
        Tuple of (best_threshold, best_score)
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_score = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    logger.info(f"Best threshold: {best_threshold:.3f} with {metric}={best_score:.4f}")
    return best_threshold, best_score
