"""
Training pipeline for Delhi Air Pollution Spatio-Temporal Models
This module implements the complete training pipeline for both ConvLSTM and GNN models
"""
import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime
import json
import warnings
from typing import Tuple, Dict, Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import *

# Suppress warnings
warnings.filterwarnings('ignore')


class DelhiPollutionDataset:
    """
    Mock dataset for Delhi pollution data
    """
    def __init__(self, features: np.ndarray, targets: np.ndarray, sequence_length: int = 12):
        """
        Args:
            features: Input features array
            targets: Target values array
            sequence_length: Length of input sequence
        """
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def create_sequences(data: np.ndarray, seq_length: int, pred_horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create input-output sequences from time series data
    Args:
        data: Input data array
        seq_length: Length of input sequence
        pred_horizon: How many steps ahead to predict
    Returns:
        X: Input sequences
        y: Target sequences
    """
    sequences = []
    targets = []
    
    for i in range(len(data) - seq_length - pred_horizon + 1):
        seq = data[i:(i + seq_length)]
        target = data[(i + seq_length):(i + seq_length + pred_horizon)]
        sequences.append(seq)
        targets.append(target)
    
    return np.array(sequences), np.array(targets)


def prepare_model_data(df: pd.DataFrame, model_type: str = 'convlstm', 
                      grid_size: Tuple[int, int] = (20, 20), seq_length: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for model training
    Args:
        df: DataFrame with engineered features
        model_type: 'convlstm' or 'gnn'
        grid_size: Size of the grid (rows, cols)
        seq_length: Length of input sequence
    Returns:
        X, y: Input and target arrays ready for model training
    """
    # Determine number of features from the DataFrame
    # Count numeric columns as features (excluding timestamp and ID columns)
    feature_cols = [col for col in df.columns if col not in ['timestamp', 'grid_cell_id', 'source']]
    n_features = len(feature_cols)
    
    if model_type == 'convlstm':
        # For ConvLSTM: we need to reshape data to include spatial dimensions
        n_samples = min(100, len(df) // (grid_size[0] * grid_size[1]))  # Limit for demo
        
        # Create synthetic data in the right format
        # Shape: (n_samples, seq_len, n_features, grid_height, grid_width)
        X_synthetic = np.random.randn(n_samples, seq_length, n_features, grid_size[0], grid_size[1])
        y_synthetic = np.random.randn(n_samples, 1, n_features, grid_size[0], grid_size[1])
        
        return X_synthetic, y_synthetic
    
    elif model_type == 'gnn':
        # For GNN: we need to structure data as nodes in a graph
        n_nodes = grid_size[0] * grid_size[1]
        n_samples = min(100, len(df) // n_nodes)  # Limit for demo
        
        # Create synthetic data in the right format
        # Shape: (n_samples, seq_len, n_nodes, n_features)
        X_synthetic = np.random.randn(n_samples, seq_length, n_nodes, n_features)
        y_synthetic = np.random.randn(n_samples, 1, n_nodes, n_features)
        
        return X_synthetic, y_synthetic
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class ModelTrainer:
    """
    Training pipeline for spatio-temporal pollution models
    """
    def __init__(self, model, model_type: str, device=None):
        """
        Args:
            model: The model to train
            model_type: 'convlstm' or 'gnn'
            device: Device to train on (not used in mock implementation)
        """
        self.model = model
        self.model_type = model_type
        
        # Initialize training parameters
        self.optimizer = None
        self.scheduler = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        print(f"ModelTrainer initialized for {model_type} model (mock implementation)")
    
    def setup_optimizer(self, lr: float = 1e-3, weight_decay: float = 1e-5):
        """
        Setup optimizer and scheduler (mock)
        """
        print(f"Mock optimizer setup: Adam with lr={lr}, weight_decay={weight_decay}")
    
    def prepare_dataloaders(self, X_train: np.ndarray, y_train: np.ndarray, 
                           X_val: np.ndarray, y_val: np.ndarray, 
                           batch_size: int = 16, shuffle: bool = True) -> Tuple:
        """
        Prepare data loaders for training and validation (mock)
        """
        # Create mock dataset objects
        train_dataset = DelhiPollutionDataset(X_train, y_train)
        val_dataset = DelhiPollutionDataset(X_val, y_val)
        
        # In the mock implementation, we'll just return the datasets
        print(f"Mock dataloaders created: train batches={len(train_dataset)}, val batches={len(val_dataset)}")
        
        return train_dataset, val_dataset
    
    def train_epoch(self, train_loader) -> float:
        """
        Train for one epoch (mock)
        """
        print("Running mock training epoch...")
        # Simulate some training by returning a random loss that decreases slightly
        import random
        loss = max(0.1, random.random() * 0.5)  # Random loss between 0.1 and 0.5
        return loss
    
    def validate_epoch(self, val_loader) -> float:
        """
        Validate for one epoch (mock)
        """
        print("Running mock validation epoch...")
        import random
        loss = max(0.1, random.random() * 0.6)  # Random loss between 0.1 and 0.6
        return loss
    
    def train(self, train_loader, val_loader, 
              epochs: int = 100, early_stopping_patience: int = 10) -> Dict:
        """
        Train the model
        """
        print(f"Starting mock training for {epochs} epochs...")
        
        no_improve_count = 0
        
        for epoch in range(epochs):
            print(f"\\nEpoch {epoch+1}/{epochs}")
            print("-" * 30)
            
            # Train epoch
            train_loss = self.train_epoch(train_loader)
            
            # Validate epoch
            val_loss = self.validate_epoch(val_loader)
            
            # Store losses
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Mock Train Loss: {train_loss:.6f}, Mock Val Loss: {val_loss:.6f}")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                no_improve_count = 0
                print(f"New best mock validation loss: {val_loss:.6f}")
            else:
                no_improve_count += 1
            
            # Early stopping (mock)
            if no_improve_count >= early_stopping_patience:
                print(f"Mock early stopping triggered after {epoch+1} epochs")
                break
        
        print("\\nMock training completed!")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
    
    def save_checkpoint(self, filepath: str, epoch: int = None, optimizer_state=None):
        """
        Save model checkpoint (mock)
        """
        # Create models directory if it doesn't exist
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        full_path = os.path.join(MODELS_DIR, filepath)
        
        checkpoint = {
            'epoch': epoch if epoch is not None else len(self.train_losses),
            'model_type': self.model_type,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
        
        with open(full_path + '.json', 'w') as f:
            json.dump(checkpoint, f)
        
        print(f"Mock checkpoint saved to: {full_path}.json")


def train_model(model_type: str = 'convlstm', epochs: int = 5, 
                batch_size: int = 4, lr: float = 1e-3):
    """
    Complete training pipeline (mock implementation)
    """
    print(f"Starting {model_type} model training pipeline (mock)...")
    
    # Create mock data for training
    print("Creating mock training data...")
    
    if model_type == 'convlstm':
        # For ConvLSTM: (n_samples, seq_len, n_features, grid_height, grid_width)
        n_samples, seq_len, n_features, grid_height, grid_width = 20, 12, 10, 10, 10
        X = np.random.randn(n_samples, seq_len, n_features, grid_height, grid_width)
        y = np.random.randn(n_samples, 1, n_features, grid_height, grid_width)
    elif model_type == 'gnn':
        # For GNN: (n_samples, seq_len, n_nodes, n_features)
        n_samples, seq_len, n_nodes, n_features = 20, 12, 100, 10  # 10x10 grid = 100 nodes
        X = np.random.randn(n_samples, seq_len, n_nodes, n_features)
        y = np.random.randn(n_samples, 1, n_nodes, n_features)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Split data into train and validation sets
    split_idx = int(0.8 * n_samples)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"Mock training samples: {len(X_train)}, Mock validation samples: {len(X_val)}")
    
    # Create mock model
    print("Creating mock model...")
    from models.spatio_temporal_model import PollutionPredictionModel
    model = PollutionPredictionModel(model_type=model_type)
    
    # Create trainer
    trainer = ModelTrainer(model, model_type)
    
    # Setup optimizer
    trainer.setup_optimizer(lr=lr)
    
    # Prepare data loaders
    train_loader, val_loader = trainer.prepare_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    
    # Train the model
    history = trainer.train(train_loader, val_loader, epochs=epochs)
    
    # Save the mock model
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_filename = f"delhi_pollution_{model_type}_model_{timestamp}.pth"
    trainer.save_checkpoint(model_filename, epoch=epochs)
    
    # Save training history
    history_path = os.path.join(MODELS_DIR, f"training_history_{model_type}_{timestamp}.json")
    with open(history_path, 'w') as f:
        json.dump(history, f)
    
    print(f"Mock training history saved to: {history_path}")
    
    return trainer, history


def main():
    """
    Main function to demonstrate the training pipeline
    """
    print("Starting Delhi Air Pollution Model Training Pipeline (mock implementation)...")
    
    # Train ConvLSTM model
    print("\\n" + "="*60)
    print("TRAINING CONV LSTM MODEL (MOCK)")
    print("="*60)
    
    convlstm_trainer, convlstm_history = train_model(
        model_type='convlstm',
        epochs=3,  # Reduced for demo
        batch_size=2,  # Reduced for demo
        lr=1e-3
    )
    
    # Train GNN model
    print("\\n" + "="*60)
    print("TRAINING GNN MODEL (MOCK)")
    print("="*60)
    
    gnn_trainer, gnn_history = train_model(
        model_type='gnn',
        epochs=3,  # Reduced for demo
        batch_size=2,  # Reduced for demo
        lr=1e-3
    )
    
    print(f"\\nMock Training pipeline completed!")
    print(f"Mock models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()