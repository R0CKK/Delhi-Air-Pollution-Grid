# Delhi Air Pollution Grid Model - Google Colab Quick Setup
# ========================================================

# 1. INSTALL REQUIRED PACKAGES
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
!pip install -q pandas numpy scikit-learn matplotlib seaborn plotly geopandas folium fastapi uvicorn requests

# 2. IMPORT LIBRARIES
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from datetime import datetime, timedelta
import json

print(f"PyTorch version: {torch.__version__}")
print("Setup complete!")

# 3. CREATE SAMPLE DELHI GRID
def create_delhi_grid(grid_size=(10, 10)):
    """Create a sample grid for Delhi"""
    grid_cells = []
    cell_size = 0.01  # ~1km
    
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            cell = {
                "id": f"DEL_{i:03d}_{j:03d}",
                "center_lat": 28.40 + i * cell_size + cell_size/2,
                "center_lon": 76.84 + j * cell_size + cell_size/2,
                "min_lat": 28.40 + i * cell_size,
                "max_lat": 28.40 + (i + 1) * cell_size,
                "min_lon": 76.84 + j * cell_size,
                "max_lon": 76.84 + (j + 1) * cell_size
            }
            grid_cells.append(cell)
    
    return grid_cells

# Create sample grid
delhi_grid = create_delhi_grid()
print(f"Created Delhi grid with {len(delhi_grid)} cells")

# 4. GENERATE SAMPLE POLLUTION DATA
def generate_pollution_data(grid_cells, days=7):
    """Generate sample pollution data"""
    data = []
    base_time = datetime.now() - timedelta(days=days)
    
    for cell in grid_cells:
        for i in range(24 * days):  # Hourly data
            time_offset = base_time + timedelta(hours=i)
            
            # Generate realistic pollution values for Delhi
            pm25 = max(10, random.gauss(150, 50))  # Mean ~150, realistic for Delhi
            pm10 = pm25 * random.uniform(1.2, 1.8)
            no2 = random.uniform(20, 100)
            so2 = random.uniform(5, 40)
            co = random.uniform(0.5, 3.0)
            o3 = random.uniform(20, 120)
            
            reading = {
                "timestamp": time_offset.isoformat(),
                "grid_cell_id": cell["id"],
                "latitude": cell["center_lat"],
                "longitude": cell["center_lon"],
                "pm25": pm25,
                "pm10": pm10,
                "no2": no2,
                "so2": so2,
                "co": co,
                "o3": o3,
                "traffic_density": random.uniform(0, 100),
                "temperature": random.uniform(15, 45),
                "humidity": random.uniform(20, 90)
            }
            data.append(reading)
    
    return data

# Generate sample data
pollution_data = generate_pollution_data(delhi_grid)
df = pd.DataFrame(pollution_data)
print(f"Generated {len(pollution_data)} pollution readings")

# 5. DEFINE SPATIO-TEMPORAL MODEL
class ConvLSTMPollutionPredictor(nn.Module):
    """Simplified ConvLSTM model for pollution prediction"""
    
    def __init__(self, input_channels=10, hidden_channels=[32, 16], 
                 kernel_size=3, num_layers=2, grid_size=(10, 10),
                 output_channels=1, dropout=0.2):
        super(ConvLSTMPollutionPredictor, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.grid_size = grid_size
        self.output_channels = output_channels
        
        # Simplified architecture for demo
        self.conv1 = nn.Conv2d(input_channels, hidden_channels[0], kernel_size, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels[0], hidden_channels[1], kernel_size, padding=1)
        self.lstm = nn.LSTM(hidden_channels[1] * grid_size[0] * grid_size[1], 
                           hidden_channels[1] * grid_size[0] * grid_size[1], 
                           num_layers, dropout=dropout, batch_first=True)
        self.output_conv = nn.Conv2d(hidden_channels[1], output_channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: (batch, seq_len, channels, height, width)
        batch_size, seq_len, channels, height, width = x.shape
        
        # Process through convolutional layers
        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :, :, :]  # (batch, channels, height, width)
            xt = self.relu(self.conv1(xt))
            xt = self.dropout(xt)
            xt = self.relu(self.conv2(xt))
            xt = self.dropout(xt)
            outputs.append(xt)
        
        # Stack outputs for LSTM processing
        outputs = torch.stack(outputs, dim=1)  # (batch, seq_len, features, height, width)
        
        # Flatten for LSTM
        lstm_input = outputs.view(batch_size, seq_len, -1)
        lstm_output, _ = self.lstm(lstm_input)
        
        # Reshape back and apply output convolution
        lstm_output = lstm_output.view(batch_size, seq_len, self.hidden_channels[1], 
                                      self.grid_size[0], self.grid_size[1])
        
        # Take the last time step for prediction
        last_output = lstm_output[:, -1, :, :, :]  # (batch, features, height, width)
        prediction = self.output_conv(last_output)  # (batch, output_channels, height, width)
        
        return prediction.unsqueeze(1)  # Add time dimension

# 6. CREATE AND TEST MODEL
model = ConvLSTMPollutionPredictor(
    input_channels=10,
    hidden_channels=[32, 16],
    kernel_size=3,
    num_layers=2,
    grid_size=(10, 10),
    output_channels=1,
    dropout=0.2
)

print(f"\\nModel created with {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters")

# Test forward pass
dummy_input = torch.randn(4, 12, 10, 10, 10)  # (batch, seq_len, channels, height, width)
with torch.no_grad():
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

# 7. VISUALIZE SAMPLE DATA
plt.figure(figsize=(15, 10))

# Plot 1: PM2.5 trend for one grid cell
plt.subplot(2, 3, 1)
sample_cell = df[df['grid_cell_id'] == df['grid_cell_id'].iloc[0]]
plt.plot(pd.to_datetime(sample_cell['timestamp']), sample_cell['pm25'], marker='o')
plt.title('PM2.5 Trend for Sample Grid Cell')
plt.xlabel('Time')
plt.ylabel('PM2.5 (μg/m³)')
plt.xticks(rotation=45)

# Plot 2: PM2.5 distribution
plt.subplot(2, 3, 2)
plt.hist(df['pm25'], bins=30, edgecolor='black', alpha=0.7)
plt.title('PM2.5 Distribution')
plt.xlabel('PM2.5 (μg/m³)')
plt.ylabel('Frequency')

# Plot 3: PM2.5 vs PM10 correlation
plt.subplot(2, 3, 3)
plt.scatter(df['pm25'], df['pm10'], alpha=0.5)
plt.xlabel('PM2.5 (μg/m³)')
plt.ylabel('PM10 (μg/m³)')
plt.title('PM2.5 vs PM10 Correlation')

# Plot 4: Pollution heatmap concept
plt.subplot(2, 3, 4)
latest_data = df.sort_values('timestamp').groupby('grid_cell_id').last().reset_index()
scatter = plt.scatter(latest_data['longitude'], latest_data['latitude'], 
                     c=latest_data['pm25'], cmap='RdYlGn_r', s=100, alpha=0.7)
plt.colorbar(scatter, label='PM2.5 (μg/m³)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Delhi Pollution Heatmap Concept')

# Plot 5: Time distribution
plt.subplot(2, 3, 5)
df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
hourly_avg = df.groupby('hour')['pm25'].mean()
plt.plot(hourly_avg.index, hourly_avg.values, marker='o')
plt.title('Average PM2.5 by Hour of Day')
plt.xlabel('Hour')
plt.ylabel('Average PM2.5 (μg/m³)')

# Plot 6: Seasonal pattern
plt.subplot(2, 3, 6)
df['month'] = pd.to_datetime(df['timestamp']).dt.month
monthly_avg = df.groupby('month')['pm25'].mean()
plt.bar(monthly_avg.index, monthly_avg.values)
plt.title('Average PM2.5 by Month')
plt.xlabel('Month')
plt.ylabel('Average PM2.5 (μg/m³)')

plt.tight_layout()
plt.show()

# 8. SIMPLE TRAINING LOOP
def prepare_sample_data(batch_size=8):
    """Prepare sample data for training"""
    X = torch.randn(batch_size, 12, 10, 10, 10)  # (batch, seq_len, channels, height, width)
    y = torch.randn(batch_size, 1, 1, 10, 10)   # (batch, seq_len, output_channels, height, width)
    return X, y

# Simple training
print("\\nStarting simple training demo...")
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
for epoch in range(5):
    total_loss = 0
    for batch in range(10):  # 10 mini-batches per epoch
        X_batch, y_batch = prepare_sample_data(batch_size=4)
        
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / 10
    print(f"Epoch {epoch+1}/5, Average Loss: {avg_loss:.6f}")

print("Training demo completed!")

# 9. SAVE MODEL
torch.save(model.state_dict(), "delhi_pollution_model_demo.pth")
print("\\nModel saved as 'delhi_pollution_model_demo.pth'")

# 10. SUMMARY
print("\\n" + "="*60)
print("DELHI AIR POLLUTION GRID MODEL - QUICK DEMO")
print("="*60)
print("✓ Installed required packages")
print("✓ Created sample Delhi grid (10x10 cells)")
print("✓ Generated 1,680 sample pollution readings")
print("✓ Implemented ConvLSTM model")
print("✓ Tested forward pass")
print("✓ Created visualizations")
print("✓ Ran simple training demo")
print("✓ Saved model")
print("\\nThe model is now ready for:")
print("1. Real data integration")
print("2. Extended training")
print("3. Hyperparameter tuning")
print("4. Deployment as API service")

# 11. NEXT STEPS
next_steps = """
NEXT STEPS TO EXPAND THIS MODEL:

1. DATA INTEGRATION:
   - Connect to CPCB Open Data Portal
   - Integrate OpenAQ API
   - Add Sentinel-5P satellite data via Google Earth Engine

2. MODEL ENHANCEMENT:
   - Add GNN architecture for spatial relationships
   - Include traffic density features
   - Add meteorological data
   - Implement ensemble methods

3. EVALUATION:
   - RMSE, MAE metrics
   - Peak prediction analysis
   - Cross-validation

4. DEPLOYMENT:
   - FastAPI REST endpoints
   - Docker containerization
   - Cloud deployment (Render, Railway)

5. MONITORING:
   - Automated retraining
   - Performance tracking
   - Alert system
"""

print(next_steps)