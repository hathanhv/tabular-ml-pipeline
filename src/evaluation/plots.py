"""
Module Vẽ Biểu Đồ Đánh Giá (Evaluation Plots)
=============================================
Mục đích: Tạo các biểu đồ để visualize performance của mô hình.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

try:
    from sklearn.calibration import calibration_curve
except ImportError:
    # Fallback for older sklearn versions
    try:
        from sklearn.metrics import calibration_curve
    except ImportError:
        calibration_curve = None

from src.utils import get_logger

logger = get_logger(__name__)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    normalize: bool = False,
    title: str = 'Confusion Matrix',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: Target class names
        normalize: Normalize values (True for percentages)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=labels if labels else 'auto',
        yticklabels=labels if labels else 'auto',
        ax=ax,
        cbar_kws={'label': 'Percentage' if normalize else 'Count'}
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to: {save_path}")
    
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = 'ROC Curve',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ ROC curve.
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities (for positive class)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2, 
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    
    # Plot diagonal (random classifier)
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
            label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved ROC curve to: {save_path}")
    
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = 'Precision-Recall Curve',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ Precision-Recall curve.
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities (for positive class)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    # Calculate PR curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    avg_precision = average_precision_score(y_true, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot PR curve
    ax.plot(recall, precision, color='darkorange', lw=2,
            label=f'PR curve (AP = {avg_precision:.3f})')
    
    # Plot baseline (random classifier)
    baseline = np.sum(y_true) / len(y_true)
    ax.axhline(y=baseline, color='navy', linestyle='--', lw=2,
               label=f'Random Classifier (AP = {baseline:.3f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved PR curve to: {save_path}")
    
    return fig


def plot_feature_importance(
    feature_importance: pd.DataFrame,
    top_n: int = 20,
    title: str = 'Feature Importance',
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ biểu đồ feature importance.
    
    Args:
        feature_importance: DataFrame với columns ['feature', 'importance']
        top_n: Số lượng features quan trọng nhất để hiển thị
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    # Sort by importance and get top N
    fi = feature_importance.sort_values('importance', ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create horizontal bar plot
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(fi)))
    ax.barh(range(len(fi)), fi['importance'], color=colors)
    ax.set_yticks(range(len(fi)))
    ax.set_yticklabels(fi['feature'])
    ax.invert_yaxis()  # Highest at top
    
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved feature importance plot to: {save_path}")
    
    return fig


def plot_learning_curve(
    train_scores: List[float],
    val_scores: List[float],
    metric_name: str = 'Score',
    title: str = 'Learning Curve',
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ learning curve (train vs validation scores).
    
    Args:
        train_scores: Training scores per iteration
        val_scores: Validation scores per iteration
        metric_name: Name of the metric
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    iterations = range(1, len(train_scores) + 1)
    
    ax.plot(iterations, train_scores, 'o-', color='blue', 
            label=f'Training {metric_name}', linewidth=2, markersize=4)
    ax.plot(iterations, val_scores, 's-', color='red', 
            label=f'Validation {metric_name}', linewidth=2, markersize=4)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved learning curve to: {save_path}")
    
    return fig


def plot_calibration_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
    title: str = 'Calibration Curve',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ calibration curve (reliability diagram).
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities
        n_bins: Number of bins for calibration
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    if calibration_curve is None:
        logger.warning("calibration_curve not available in this sklearn version")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'Calibration curve not available\n(sklearn version issue)',
                ha='center', va='center', fontsize=14)
        return fig
    
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins
    )
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot calibration curve
    ax.plot(mean_predicted_value, fraction_of_positives, 's-',
            color='darkorange', lw=2, label='Model')
    
    # Plot perfectly calibrated
    ax.plot([0, 1], [0, 1], '--', color='gray', lw=2, 
            label='Perfectly Calibrated')
    
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Fraction of Positives', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved calibration curve to: {save_path}")
    
    return fig


def plot_cv_scores(
    cv_results: Dict[str, Dict[str, Any]],
    metric_names: Optional[List[str]] = None,
    title: str = 'Cross-Validation Scores',
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ CV scores cho nhiều metrics.
    
    Args:
        cv_results: Dictionary từ calculate_cv_metrics()
        metric_names: List of metrics to plot (None = all)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    if metric_names is None:
        metric_names = list(cv_results.keys())
    
    fig, axes = plt.subplots(1, len(metric_names), figsize=figsize)
    if len(metric_names) == 1:
        axes = [axes]
    
    for idx, metric_name in enumerate(metric_names):
        if metric_name not in cv_results:
            continue
            
        scores = cv_results[metric_name]['scores']
        mean_score = cv_results[metric_name]['mean']
        std_score = cv_results[metric_name]['std']
        
        ax = axes[idx]
        
        # Plot individual fold scores
        folds = range(1, len(scores) + 1)
        ax.plot(folds, scores, 'o-', linewidth=2, markersize=8)
        
        # Plot mean line
        ax.axhline(y=mean_score, color='red', linestyle='--', 
                   linewidth=2, label=f'Mean = {mean_score:.4f}')
        
        # Plot std band
        ax.fill_between(folds, 
                        mean_score - std_score, 
                        mean_score + std_score,
                        alpha=0.2, color='red',
                        label=f'±1 Std = {std_score:.4f}')
        
        ax.set_xlabel('Fold', fontsize=10)
        ax.set_ylabel(metric_name.replace('_', ' ').title(), fontsize=10)
        ax.set_title(f'{metric_name.upper()}', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(folds)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved CV scores plot to: {save_path}")
    
    return fig


def plot_model_comparison(
    model_results: pd.DataFrame,
    metric_col: str = 'accuracy',
    title: str = 'Model Comparison',
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ biểu đồ so sánh nhiều models.
    
    Args:
        model_results: DataFrame từ compare_models()
        metric_col: Metric column to plot
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by metric
    df = model_results.sort_values(metric_col, ascending=True)
    
    # Create horizontal bar plot
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df)))
    bars = ax.barh(range(len(df)), df[metric_col], color=colors)
    
    # Add value labels on bars
    for idx, (bar, value) in enumerate(zip(bars, df[metric_col])):
        ax.text(value, bar.get_y() + bar.get_height()/2, 
                f'{value:.4f}', 
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index)
    ax.set_xlabel(metric_col.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved model comparison plot to: {save_path}")
    
    return fig


def save_all_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    feature_importance: Optional[pd.DataFrame] = None,
    output_dir: str = "outputs/plots",
    prefix: str = "model"
) -> None:
    """
    Lưu tất cả các plots vào thư mục.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        feature_importance: Feature importance DataFrame (optional)
        output_dir: Output directory
        prefix: Prefix for filenames
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Generating all plots with prefix '{prefix}'...")
    
    # Confusion Matrix
    plot_confusion_matrix(
        y_true, y_pred,
        save_path=f"{output_dir}/{prefix}_confusion_matrix.png"
    )
    plt.close()
    
    # ROC Curve
    plot_roc_curve(
        y_true, y_pred_proba,
        save_path=f"{output_dir}/{prefix}_roc_curve.png"
    )
    plt.close()
    
    # PR Curve
    plot_precision_recall_curve(
        y_true, y_pred_proba,
        save_path=f"{output_dir}/{prefix}_pr_curve.png"
    )
    plt.close()
    
    # Calibration Curve
    plot_calibration_curve(
        y_true, y_pred_proba,
        save_path=f"{output_dir}/{prefix}_calibration.png"
    )
    plt.close()
    
    # Feature Importance (if provided)
    if feature_importance is not None:
        plot_feature_importance(
            feature_importance,
            save_path=f"{output_dir}/{prefix}_feature_importance.png"
        )
        plt.close()
    
    logger.info(f"All plots saved to: {output_dir}")

