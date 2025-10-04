"""
PyTorch Integration for Delhi Air Pollution Grid Model
This module implements ConvLSTM and GNN architectures for spatio-temporal pollution prediction
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime
import warnings

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import *

# Suppress warnings
warnings.filterwarnings('ignore')


class ConvLSTMPollutionPredictor(nn.Module):
    """
    ConvLSTM-based model for spatio-temporal air pollution prediction
    Uses convolutional layers to capture spatial relationships and LSTM layers to capture temporal patterns
    """
    def __init__(self, input_channels: int = 10, hidden_channels: list = [64, 32], 
                 kernel_size: int = 3, num_layers: int = 2, grid_size: tuple = (20, 20),
                 output_channels: int = 1, dropout: float = 0.2):
        """
        Args:
            input_channels: Number of input channels (pollutants + features)
            hidden_channels: List of hidden channel sizes for each layer
            kernel_size: Size of the convolutional kernel
            num_layers: Number of ConvLSTM layers
            grid_size: (height, width) of the Delhi grid
            output_channels: Number of output channels (usually 1 for single pollutant prediction)
            dropout: Dropout rate
        """
        super(ConvLSTMPollutionPredictor, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.grid_size = grid_size
        self.output_channels = output_channels
        
        # Build ConvLSTM layers
        self.convlstm_layers = nn.ModuleList()
        channels = [input_channels] + hidden_channels
        
        for i in range(num_layers):
            convlstm = ConvLSTMCell(
                input_dim=channels[i],
                hidden_dim=channels[i+1],
                kernel_size=(kernel_size, kernel_size),
                bias=True
            )
            self.convlstm_layers.append(convlstm)
        
        # Output convolution to map to desired output channels
        self.output_conv = nn.Conv2d(
            in_channels=hidden_channels[-1],
            out_channels=output_channels,
            kernel_size=1,
            padding=0
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch_size, seq_len, channels, height, width)
        Returns:
            Output tensor of shape (batch_size, output_seq_len, output_channels, height, width)
        """
        batch_size, seq_len, _, height, width = x.shape
        
        # Initialize hidden states for all layers
        hidden_states = []
        cell_states = []
        
        for i in range(self.num_layers):
            hidden_states.append(
                torch.zeros(batch_size, self.hidden_channels[i], height, width).to(x.device)
            )
            cell_states.append(
                torch.zeros(batch_size, self.hidden_channels[i], height, width).to(x.device)
            )
        
        # Process through time steps
        outputs = []
        for t in range(seq_len):
            input_t = x[:, t, :, :, :]  # Shape: (batch, channels, height, width)
            
            # Forward through ConvLSTM layers
            layer_input = input_t
            for i, convlstm in enumerate(self.convlstm_layers):
                h, c = convlstm(input_tensor=layer_input, cur_state=[hidden_states[i], cell_states[i]])
                hidden_states[i] = h
                cell_states[i] = c
                layer_input = self.dropout(h)
            
            # Use the last hidden state as output for this time step
            output = self.output_conv(layer_input)
            outputs.append(output)
        
        # Stack outputs across time dimension
        outputs = torch.stack(outputs, dim=1)  # Shape: (batch, seq_len, output_channels, height, width)
        
        return outputs


class ConvLSTMCell(nn.Module):
    """
    ConvLSTM Cell implementation
    """
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: tuple, bias: bool):
        """
        Args:
            input_dim: Number of input channels
            hidden_dim: Number of hidden channels
            kernel_size: Size of the convolutional kernel (height, width)
            bias: Whether to use bias in convolutions
        """
        super(ConvLSTMCell, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias
        
        # Combined convolution for all gates
        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,  # For input, forget, output, and candidate gates
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias
        )

    def forward(self, input_tensor: torch.Tensor, cur_state: list) -> tuple:
        """
        Forward pass of ConvLSTM Cell
        """
        h_cur, c_cur = cur_state
        
        # Concatenate input and hidden state
        combined = torch.cat([input_tensor, h_cur], dim=1)  # Concatenate along channel dimension
        
        # Apply convolution
        combined_conv = self.conv(combined)
        
        # Split into gates
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        # Apply activation functions
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        # Update cell state
        c_next = f * c_cur + i * g
        
        # Update hidden state
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

    def init_hidden(self, batch_size: int, image_size: tuple) -> tuple:
        """
        Initialize hidden state
        """
        height, width = image_size
        return (torch.zeros(batch_size, self.hidden_dim, height, width),
                torch.zeros(batch_size, self.hidden_dim, height, width))


class GraphPollutionPredictor(nn.Module):
    """
    GNN-based model for spatio-temporal air pollution prediction
    Uses Graph Neural Networks to capture spatial relationships between grid cells
    """
    def __init__(self, input_features: int = 10, hidden_dim: int = 128, output_features: int = 1, 
                 num_layers: int = 3, sequence_length: int = 24, grid_size: tuple = (20, 20)):
        """
        Args:
            input_features: Number of input features per grid cell
            hidden_dim: Hidden dimension size
            output_features: Number of output features per grid cell
            num_layers: Number of GNN layers
            sequence_length: Length of temporal sequence to process
            grid_size: (rows, cols) of the Delhi grid
        """
        super(GraphPollutionPredictor, self).__init__()
        
        self.input_features = input_features
        self.hidden_dim = hidden_dim
        self.output_features = output_features
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.grid_size = grid_size
        self.num_nodes = grid_size[0] * grid_size[1]
        
        # Create a grid-based adjacency matrix
        self.adjacency_matrix = self._create_grid_adjacency_matrix()
        
        # LSTM to process temporal sequences
        self.temporal_encoder = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Graph neural network layers
        self.gnn_layers = nn.ModuleList()
        in_features = hidden_dim
        for i in range(num_layers):
            out_features = hidden_dim if i < num_layers - 1 else output_features
            self.gnn_layers.append(GraphConvolution(in_features, out_features))
            in_features = out_features
        
        # Activation and normalization
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def _create_grid_adjacency_matrix(self) -> torch.Tensor:
        """
        Create adjacency matrix for grid structure where each cell is connected to its neighbors
        """
        rows, cols = self.grid_size
        num_nodes = rows * cols
        
        adj = torch.zeros(num_nodes, num_nodes)
        
        for i in range(rows):
            for j in range(cols):
                current_idx = i * cols + j
                
                # Connect to adjacent cells (up, down, left, right)
                neighbors = [
                    (i-1, j),  # Up
                    (i+1, j),  # Down
                    (i, j-1),  # Left
                    (i, j+1)   # Right
                ]
                
                for ni, nj in neighbors:
                    if 0 <= ni < rows and 0 <= nj < cols:
                        neighbor_idx = ni * cols + nj
                        adj[current_idx, neighbor_idx] = 1.0
                        adj[neighbor_idx, current_idx] = 1.0  # Undirected graph
        
        return adj
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch_size, seq_len, num_nodes, features)
        Returns:
            Output tensor of shape (batch_size, output_seq_len, num_nodes, output_features)
        """
        batch_size, seq_len, num_nodes, features = x.shape
        
        # Process with LSTM to encode temporal patterns
        lstm_outputs = []
        for t in range(seq_len):
            # Reshape to (batch_size, num_nodes, features) for the current time step
            x_t = x[:, t, :, :]  # Shape: (batch_size, num_nodes, features)
            
            # Process through LSTM (treating nodes as sequence elements)
            lstm_out, _ = self.temporal_encoder(x_t)  # Shape: (batch_size, num_nodes, hidden_dim)
            lstm_outputs.append(lstm_out)
        
        # Process through GNN layers
        gnn_output = lstm_outputs[-1]  # Use the last time step output
        
        for i, gnn_layer in enumerate(self.gnn_layers):
            # Apply graph convolution
            gnn_output = gnn_layer(gnn_output, self.adjacency_matrix)
            
            # Apply activation and dropout except for the last layer
            if i < len(self.gnn_layers) - 1:
                gnn_output = self.relu(gnn_output)
                gnn_output = self.dropout(gnn_output)
        
        # Add back the sequence dimension for consistency
        gnn_output = gnn_output.unsqueeze(1)  # Shape: (batch_size, 1, num_nodes, output_features)
        
        # Expand to match expected output sequence length
        gnn_output = gnn_output.expand(-1, seq_len, -1, -1)
        
        return gnn_output


class GraphConvolution(nn.Module):
    """
    Simple graph convolution layer
    """
    def __init__(self, input_dim: int, output_dim: int, bias: bool = True):
        super(GraphConvolution, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """
        Initialize parameters
        """
        stdv = 1. / np.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, input_tensor: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            input_tensor: Input features of shape (batch_size, num_nodes, features)
            adj_matrix: Adjacency matrix of shape (num_nodes, num_nodes)
        Returns:
            Output features of shape (batch_size, num_nodes, output_dim)
        """
        # Add self-loops to adjacency matrix
        adj = adj_matrix + torch.eye(adj_matrix.size(0)).to(adj_matrix.device)
        
        # Normalize adjacency matrix
        d = torch.sum(adj, dim=1)  # Degree of each node
        d_inv_sqrt = torch.pow(d, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        normalized_adj = torch.matmul(torch.matmul(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        
        # Apply graph convolution
        support = torch.matmul(input_tensor, self.weight)  # (batch_size, num_nodes, output_dim)
        output = torch.matmul(normalized_adj.unsqueeze(0), support)  # (batch_size, num_nodes, output_dim)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output


class ModelTrainer:
    """
    Training pipeline for spatio-temporal pollution models
    """
    def __init__(self, model: nn.Module, model_type: str, device: torch.device = None):
        """
        Args:
            model: The model to train
            model_type: 'convlstm' or 'gnn'
            device: Device to train on
        """
        self.model = model
        self.model_type = model_type
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize training parameters
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
        print(f"ModelTrainer initialized for {model_type} model on {self.device}")
    
    def setup_optimizer(self, lr: float = 1e-3, weight_decay: float = 1e-5):
        """
        Setup optimizer and scheduler
        """
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        print(f"Optimizer setup: Adam with lr={lr}, weight_decay={weight_decay}")
    
    def prepare_dataloaders(self, X_train: np.ndarray, y_train: np.ndarray, 
                           X_val: np.ndarray, y_val: np.ndarray, 
                           batch_size: int = 16, shuffle: bool = True) -> tuple:
        """
        Prepare data loaders for training and validation
        """
        # Convert to tensor datasets
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"Dataloaders created: train batches={len(train_loader)}, val batches={len(val_loader)}")
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # Move data to device
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            
            # Calculate loss
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}")
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate_epoch(self, val_loader: DataLoader) -> float:
        """
        Validate for one epoch
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data, target in val_loader:
                # Move data to device
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output = self.model(data)
                
                # Calculate loss
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        return avg_loss
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 100, early_stopping_patience: int = 10) -> dict:
        """
        Train the model
        """
        print(f"Starting training for {epochs} epochs...")
        
        no_improve_count = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 30)
            
            # Train epoch
            train_loss = self.train_epoch(train_loader)
            
            # Validate epoch
            val_loss = self.validate_epoch(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Store losses
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict()
                no_improve_count = 0
                print(f"New best validation loss: {val_loss:.6f}")
            else:
                no_improve_count += 1
            
            # Early stopping
            if no_improve_count >= early_stopping_patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        # Load best model state
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"Loaded best model state with validation loss: {self.best_val_loss:.6f}")
        
        print("\nTraining completed!")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
    
    def save_checkpoint(self, filepath: str, epoch: int = None, optimizer_state: dict = None):
        """
        Save model checkpoint
        """
        # Create models directory if it doesn't exist
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        full_path = os.path.join(MODELS_DIR, filepath)
        
        checkpoint = {
            'epoch': epoch if epoch is not None else len(self.train_losses),
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'optimizer_state_dict': optimizer_state if optimizer_state is not None else self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
        
        torch.save(checkpoint, full_path)
        print(f"Checkpoint saved to: {full_path}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load model checkpoint
        """
        full_path = os.path.join(MODELS_DIR, filepath)
        
        if not os.path.exists(full_path):
            print(f"Checkpoint file not found: {full_path}")
            return False
        
        checkpoint = torch.load(full_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"Checkpoint loaded from: {full_path}")
        if 'epoch' in checkpoint:
            print(f"Epoch: {checkpoint['epoch']}")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        
        return True


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in the model
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    """
    Main function to demonstrate PyTorch model creation and functionality
    """
    print("Creating spatio-temporal pollution prediction models with PyTorch...")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Example: Create ConvLSTM model
    print("\n1. Creating ConvLSTM model...")
    convlstm_model = ConvLSTMPollutionPredictor(
        input_channels=10,  # Example: PM2.5, PM10, NO2, SO2, CO, O3 + weather + temporal features
        hidden_channels=[64, 32],
        kernel_size=3,
        num_layers=2,
        grid_size=(20, 20),  # Example grid size
        output_channels=1,   # Predicting PM2.5
        dropout=0.2
    )
    
    print(f"ConvLSTM Model parameters: {count_parameters(convlstm_model)}")
    print(f"ConvLSTM Model architecture: {convlstm_model}")
    
    # Example: Create GNN model
    print("\n2. Creating GNN model...")
    gnn_model = GraphPollutionPredictor(
        input_features=10,      # Example number of input features per grid cell
        hidden_dim=128,
        output_features=1,      # Predicting PM2.5
        num_layers=3,
        sequence_length=24,     # Using 24 hours of history
        grid_size=(20, 20)      # Example grid size
    )
    
    print(f"GNN Model parameters: {count_parameters(gnn_model)}")
    print(f"GNN Model architecture: {gnn_model}")
    
    # Example forward pass with dummy data
    print("\n3. Testing forward pass...")
    batch_size = 4
    seq_len = 12  # 12 time steps
    height, width = 20, 20  # Grid dimensions
    channels = 10  # Number of features
    
    # Create dummy input for ConvLSTM (batch, seq_len, channels, height, width)
    dummy_input = torch.randn(batch_size, seq_len, channels, height, width).to(device)
    
    with torch.no_grad():
        convlstm_output = convlstm_model(dummy_input)
        print(f"ConvLSTM input shape: {dummy_input.shape}")
        print(f"ConvLSTM output shape: {convlstm_output.shape}")
    
    # Create dummy input for GNN (batch, seq_len, nodes, features)
    nodes = height * width
    dummy_input_gnn = torch.randn(batch_size, seq_len, nodes, channels).to(device)
    
    with torch.no_grad():
        gnn_output = gnn_model(dummy_input_gnn)
        print(f"GNN input shape: {dummy_input_gnn.shape}")
        print(f"GNN output shape: {gnn_output.shape}")
    
    # Test training pipeline
    print("\n4. Testing training pipeline...")
    trainer = ModelTrainer(convlstm_model, 'convlstm', device=device)
    trainer.setup_optimizer(lr=1e-3)
    
    # Create dummy data for training
    X_train = np.random.randn(100, seq_len, channels, height, width)
    y_train = np.random.randn(100, 1, 1, height, width)
    X_val = np.random.randn(20, seq_len, channels, height, width)
    y_val = np.random.randn(20, 1, 1, height, width)
    
    train_loader, val_loader = trainer.prepare_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=8
    )
    
    print("Training pipeline setup complete!")
    
    # Save the model
    print("\n5. Saving model...")
    save_path = "delhi_pollution_model_convlstm_demo.pth"
    trainer.save_checkpoint(save_path, epoch=0)
    
    print("\nPyTorch models implementation completed successfully!")


if __name__ == "__main__":
    main()