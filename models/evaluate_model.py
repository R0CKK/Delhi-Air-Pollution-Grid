"""
Model Evaluation for Delhi Air Pollution Prediction
This module evaluates model performance using RMSE, MAE, and compares predictions with known pollution events
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional, Union
import os
import sys
from datetime import datetime, timedelta
import warnings
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.spatio_temporal_model import *
from models.train_model import *
from config import *

# Suppress warnings
warnings.filterwarnings('ignore')


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate evaluation metrics for pollution prediction
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
    Returns:
        Dictionary with evaluation metrics
    """
    # Flatten arrays for calculation
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Calculate metrics
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    
    # Calculate MAPE (Mean Absolute Percentage Error) with small epsilon to avoid division by zero
    mape = np.mean(np.abs((y_true_flat - y_pred_flat) / (y_true_flat + 1e-8))) * 100
    
    # Calculate R² (coefficient of determination)
    r2 = r2_score(y_true_flat, y_pred_flat)
    
    # Calculate correlation coefficient
    correlation = np.corrcoef(y_true_flat, y_pred_flat)[0, 1]
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R²': r2,
        'Correlation': correlation
    }


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """
    Evaluate the model on test data
    Args:
        model: Trained model to evaluate
        test_loader: DataLoader with test data
        device: Device to run evaluation on
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Calculate metrics
    metrics = calculate_metrics(all_targets, all_predictions)
    metrics['num_samples'] = len(all_targets)
    
    return metrics


def detect_pollution_peaks(data: np.ndarray, threshold_percentile: float = 95) -> List[int]:
    """
    Detect pollution peaks in the data
    Args:
        data: 1D array of pollution values
        threshold_percentile: Percentile above which values are considered peaks
    Returns:
        List of indices where peaks occur
    """
    threshold = np.percentile(data, threshold_percentile)
    peaks = np.where(data >= threshold)[0]
    return peaks.tolist()


def analyze_peak_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                           peak_threshold: float = 95) -> Dict:
    """
    Analyze how well the model predicts pollution peaks
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        peak_threshold: Percentile threshold for peak detection
    Returns:
        Dictionary with peak prediction analysis
    """
    # Flatten the arrays
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Detect peaks in true values
    true_peaks = detect_pollution_peaks(y_true_flat, peak_threshold)
    pred_peaks = detect_pollution_peaks(y_pred_flat, peak_threshold)
    
    # Calculate peak prediction metrics
    if len(true_peaks) > 0:
        # True positives: predicted peaks that are also true peaks
        true_peaks_set = set(true_peaks)
        pred_peaks_set = set(pred_peaks)
        
        true_positives = len(true_peaks_set.intersection(pred_peaks_set))
        false_positives = len(pred_peaks_set) - true_positives
        false_negatives = len(true_peaks_set) - true_positives
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Calculate average error for peak predictions
        peak_errors = []
        for peak_idx in true_peaks:
            if peak_idx < len(y_pred_flat):
                peak_errors.append(abs(y_true_flat[peak_idx] - y_pred_flat[peak_idx]))
        
        avg_peak_error = np.mean(peak_errors) if peak_errors else 0
        
    else:
        precision = recall = f1_score = avg_peak_error = 0
        true_positives = false_positives = false_negatives = 0
    
    return {
        'true_peak_count': len(true_peaks),
        'pred_peak_count': len(pred_peaks),
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'avg_peak_error': avg_peak_error
    }


def evaluate_spatial_performance(y_true: np.ndarray, y_pred: np.ndarray, 
                               grid_size: Tuple[int, int]) -> Dict:
    """
    Evaluate model performance at different spatial locations (grid cells)
    Args:
        y_true: Ground truth values with spatial dimensions
        y_pred: Predicted values with spatial dimensions
        grid_size: (height, width) of the grid
    Returns:
        Dictionary with spatial performance metrics
    """
    height, width = grid_size
    
    # Reshape to have spatial dimensions at the end if needed
    if len(y_true.shape) == 5:  # (batch, seq, channels, height, width)
        y_true_reshaped = y_true.reshape(-1, height, width)
        y_pred_reshaped = y_pred.reshape(-1, height, width)
    else:  # (batch, height, width) or similar
        y_true_reshaped = y_true
        y_pred_reshaped = y_pred
    
    # Calculate error for each grid cell
    spatial_errors = []
    for i in range(height):
        row_errors = []
        for j in range(width):
            cell_true = y_true_reshaped[:, i, j] if len(y_true_reshaped.shape) > 2 else y_true_reshaped[:, i]
            cell_pred = y_pred_reshaped[:, i, j] if len(y_pred_reshaped.shape) > 2 else y_pred_reshaped[:, i]
            
            rmse = np.sqrt(mean_squared_error(cell_true, cell_pred))
            mae = mean_absolute_error(cell_true, cell_pred)
            row_errors.append({'rmse': rmse, 'mae': mae})
        spatial_errors.append(row_errors)
    
    return {
        'spatial_errors': spatial_errors,
        'avg_spatial_rmse': np.mean([[cell['rmse'] for cell in row] for row in spatial_errors]),
        'std_spatial_rmse': np.std([[cell['rmse'] for cell in row] for row in spatial_errors])
    }


def evaluate_temporal_performance(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Evaluate model performance across different time periods
    Args:
        y_true: Ground truth values with temporal dimension
        y_pred: Predicted values with temporal dimension
    Returns:
        Dictionary with temporal performance metrics
    """
    # Assuming dimensions are (batch, seq_len, ...)
    if len(y_true.shape) > 2:
        seq_len = y_true.shape[1]
        temporal_metrics = []
        
        for t in range(seq_len):
            t_true = y_true[:, t].flatten()
            t_pred = y_pred[:, t].flatten()
            
            rmse = np.sqrt(mean_squared_error(t_true, t_pred))
            mae = mean_absolute_error(t_true, t_pred)
            temporal_metrics.append({'time_step': t, 'rmse': rmse, 'mae': mae})
        
        return {
            'temporal_metrics': temporal_metrics,
            'avg_temporal_rmse': np.mean([m['rmse'] for m in temporal_metrics]),
            'std_temporal_rmse': np.std([m['rmse'] for m in temporal_metrics])
        }
    else:
        return {
            'temporal_metrics': [],
            'avg_temporal_rmse': 0,
            'std_temporal_rmse': 0
        }


def create_evaluation_report(metrics: Dict, peak_analysis: Dict, 
                           spatial_analysis: Dict, temporal_analysis: Dict,
                           model_info: Dict = None) -> Dict:
    """
    Create a comprehensive evaluation report
    """
    report = {
        'timestamp': datetime.now().isoformat(),
        'overall_metrics': metrics,
        'peak_analysis': peak_analysis,
        'spatial_analysis': {
            'avg_spatial_rmse': spatial_analysis.get('avg_spatial_rmse', 0),
            'std_spatial_rmse': spatial_analysis.get('std_spatial_rmse', 0)
        },
        'temporal_analysis': {
            'avg_temporal_rmse': temporal_analysis.get('avg_temporal_rmse', 0),
            'std_temporal_rmse': temporal_analysis.get('std_temporal_rmse', 0)
        }
    }
    
    if model_info:
        report['model_info'] = model_info
    
    return report


def save_evaluation_report(report: Dict, filepath: str):
    """
    Save the evaluation report to a JSON file
    """
    # Create evaluation reports directory if it doesn't exist
    eval_dir = os.path.join(MODELS_DIR, 'evaluation_reports')
    os.makedirs(eval_dir, exist_ok=True)
    
    full_path = os.path.join(eval_dir, filepath)
    
    with open(full_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"Evaluation report saved to: {full_path}")


def plot_evaluation_results(y_true: np.ndarray, y_pred: np.ndarray, 
                          metrics: Dict, peak_analysis: Dict):
    """
    Create visualizations for model evaluation
    """
    # Flatten arrays for plotting
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Scatter plot of predictions vs actual values
    axes[0, 0].scatter(y_true_flat, y_pred_flat, alpha=0.5)
    axes[0, 0].plot([y_true_flat.min(), y_true_flat.max()], 
                    [y_true_flat.min(), y_true_flat.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Values')
    axes[0, 0].set_ylabel('Predicted Values')
    axes[0, 0].set_title(f'Predictions vs Actual (R² = {metrics["R²"]:.3f})')
    
    # 2. Time series plot (first few samples)
    sample_size = min(100, len(y_true_flat))
    time_points = range(sample_size)
    axes[0, 1].plot(time_points, y_true_flat[:sample_size], label='Actual', alpha=0.7)
    axes[0, 1].plot(time_points, y_pred_flat[:sample_size], label='Predicted', alpha=0.7)
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Pollution Level')
    axes[0, 1].set_title('Time Series Comparison')
    axes[0, 1].legend()
    
    # 3. Error distribution
    errors = y_true_flat - y_pred_flat
    axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title(f'Error Distribution (MAE = {metrics["MAE"]:.3f})')
    
    # 4. Peak prediction analysis
    axes[1, 1].bar(['True Peaks', 'Pred Peaks'], 
                   [peak_analysis['true_peak_count'], peak_analysis['pred_peak_count']], 
                   color=['blue', 'orange'], alpha=0.7)
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title(f'Peak Detection\n(Precision: {peak_analysis["precision"]:.3f}, '
                         f'Recall: {peak_analysis["recall"]:.3f})')
    
    plt.tight_layout()
    plt.show()


def comprehensive_model_evaluation(model: nn.Module, test_loader: DataLoader, 
                                 device: torch.device, model_type: str = 'convlstm',
                                 grid_size: Tuple[int, int] = (20, 20)) -> Dict:
    """
    Perform comprehensive evaluation of the model
    """
    print(f"Starting comprehensive evaluation for {model_type} model...")
    
    model.eval()
    all_predictions = []
    all_targets = []
    
    # Collect all predictions and targets
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    print(f"Evaluation data shape - Targets: {all_targets.shape}, Predictions: {all_predictions.shape}")
    
    # Calculate overall metrics
    metrics = calculate_metrics(all_targets, all_predictions)
    print("Overall Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Analyze peak predictions
    peak_analysis = analyze_peak_predictions(all_targets, all_predictions)
    print(f"\\nPeak Analysis:")
    for key, value in peak_analysis.items():
        print(f"  {key}: {value}")
    
    # Analyze spatial performance
    spatial_analysis = evaluate_spatial_performance(all_targets, all_predictions, grid_size)
    print(f"\\nSpatial Analysis:")
    print(f"  Average spatial RMSE: {spatial_analysis['avg_spatial_rmse']:.6f}")
    print(f"  Std of spatial RMSE: {spatial_analysis['std_spatial_rmse']:.6f}")
    
    # Analyze temporal performance
    temporal_analysis = evaluate_temporal_performance(all_targets, all_predictions)
    print(f"\\nTemporal Analysis:")
    print(f"  Average temporal RMSE: {temporal_analysis['avg_temporal_rmse']:.6f}")
    print(f"  Std of temporal RMSE: {temporal_analysis['std_temporal_rmse']:.6f}")
    
    # Create visualization
    plot_evaluation_results(all_targets, all_predictions, metrics, peak_analysis)
    
    # Create and save evaluation report
    model_info = {
        'model_type': model_type,
        'model_parameters': count_parameters(model),
        'grid_size': grid_size,
        'test_data_shape': all_targets.shape
    }
    
    report = create_evaluation_report(metrics, peak_analysis, spatial_analysis, 
                                    temporal_analysis, model_info)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_filename = f"model_evaluation_report_{model_type}_{timestamp}.json"
    save_evaluation_report(report, report_filename)
    
    print(f"\\nComprehensive evaluation completed!")
    print(f"Evaluation report saved as: {report_filename}")
    
    return {
        'overall_metrics': metrics,
        'peak_analysis': peak_analysis,
        'spatial_analysis': spatial_analysis,
        'temporal_analysis': temporal_analysis,
        'report': report
    }


def compare_models(model1_results: Dict, model2_results: Dict, model1_name: str, model2_name: str):
    """
    Compare two models based on their evaluation results
    """
    print(f"Model Comparison: {model1_name} vs {model2_name}")
    print("="*60)
    
    # Compare overall metrics
    print(f"\\nOverall Metrics Comparison:")
    print(f"{'Metric':<15} {model1_name:<15} {model2_name:<15} {'Difference':<15}")
    print("-" * 60)
    
    metrics_to_compare = ['RMSE', 'MAE', 'MAPE', 'R²', 'Correlation']
    for metric in metrics_to_compare:
        val1 = model1_results['overall_metrics'][metric]
        val2 = model2_results['overall_metrics'][metric]
        diff = val2 - val1
        print(f"{metric:<15} {val1:<15.6f} {val2:<15.6f} {diff:<15.6f}")
    
    # Compare peak analysis
    print(f"\\nPeak Prediction Comparison:")
    peak_metrics = ['precision', 'recall', 'f1_score', 'avg_peak_error']
    print(f"{'Metric':<15} {model1_name:<15} {model2_name:<15} {'Difference':<15}")
    print("-" * 60)
    
    for metric in peak_metrics:
        val1 = model1_results['peak_analysis'][metric]
        val2 = model2_results['peak_analysis'][metric]
        diff = val2 - val1
        print(f"{metric:<15} {val1:<15.6f} {val2:<15.6f} {diff:<15.6f}")
    
    # Compare spatial and temporal analysis
    print(f"\\nSpatial Performance Comparison:")
    m1_spatial_rmse = model1_results['spatial_analysis']['avg_spatial_rmse']
    m2_spatial_rmse = model2_results['spatial_analysis']['avg_spatial_rmse']
    print(f"  Average Spatial RMSE - {model1_name}: {m1_spatial_rmse:.6f}, {model2_name}: {m2_spatial_rmse:.6f}")
    
    print(f"\\nTemporal Performance Comparison:")
    m1_temporal_rmse = model1_results['temporal_analysis']['avg_temporal_rmse']
    m2_temporal_rmse = model2_results['temporal_analysis']['avg_temporal_rmse']
    print(f"  Average Temporal RMSE - {model1_name}: {m1_temporal_rmse:.6f}, {model2_name}: {m2_temporal_rmse:.6f}")


def main():
    """
    Main function to demonstrate model evaluation
    """
    print("Starting Delhi Air Pollution Model Evaluation...")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create sample test data (in a real scenario, this would come from your test set)
    print("\\nCreating sample evaluation data...")
    
    # Parameters for sample data
    batch_size = 10
    seq_len = 12
    n_features = 8
    grid_height, grid_width = 10, 10  # Smaller grid for demo
    n_nodes = grid_height * grid_width
    
    # For ConvLSTM: (batch, seq_len, channels, height, width)
    X_test_convlstm = torch.randn(batch_size, seq_len, n_features, grid_height, grid_width)
    y_test_convlstm = torch.randn(batch_size, 1, n_features, grid_height, grid_width)
    
    # For GNN: (batch, seq_len, nodes, features)
    X_test_gnn = torch.randn(batch_size, seq_len, n_nodes, n_features)
    y_test_gnn = torch.randn(batch_size, 1, n_nodes, n_features)
    
    # Create test datasets
    test_dataset_convlstm = DelhiPollutionDataset(X_test_convlstm.numpy(), y_test_convlstm.numpy())
    test_dataset_gnn = DelhiPollutionDataset(X_test_gnn.numpy(), y_test_gnn.numpy())
    
    # Create test data loaders
    test_loader_convlstm = DataLoader(test_dataset_convlstm, batch_size=4, shuffle=False)
    test_loader_gnn = DataLoader(test_dataset_gnn, batch_size=4, shuffle=False)
    
    print(f"Test data prepared - ConvLSTM: {X_test_convlstm.shape}, GNN: {X_test_gnn.shape}")
    
    # Create sample models for evaluation (in a real scenario, you would load trained models)
    print("\\nCreating sample models for evaluation...")
    
    # ConvLSTM model
    convlstm_model = ConvLSTMPollutionPredictor(
        input_channels=n_features,
        hidden_channels=[32, 16],
        kernel_size=3,
        num_layers=2,
        grid_size=(grid_height, grid_width),
        output_channels=n_features,
        dropout=0.2
    ).to(device)
    
    # GNN model
    gnn_model = GraphPollutionPredictor(
        input_features=n_features,
        hidden_dim=64,
        output_features=n_features,
        num_layers=2,
        sequence_length=seq_len,
        grid_size=(grid_height, grid_width)
    ).to(device)
    
    # Evaluate ConvLSTM model
    print("\\n" + "="*60)
    print("EVALUATING CONV LSTM MODEL")
    print("="*60)
    
    convlstm_results = comprehensive_model_evaluation(
        convlstm_model, test_loader_convlstm, device, 
        model_type='convlstm', grid_size=(grid_height, grid_width)
    )
    
    # Evaluate GNN model
    print("\\n" + "="*60)
    print("EVALUATING GNN MODEL")
    print("="*60)
    
    gnn_results = comprehensive_model_evaluation(
        gnn_model, test_loader_gnn, device,
        model_type='gnn', grid_size=(grid_height, grid_width)
    )
    
    # Compare models
    print("\\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    compare_models(convlstm_results, gnn_results, 'ConvLSTM', 'GNN')
    
    print("\\nModel evaluation completed!")
    print(f"Evaluation reports saved to: {os.path.join(MODELS_DIR, 'evaluation_reports')}")


if __name__ == "__main__":
    main()