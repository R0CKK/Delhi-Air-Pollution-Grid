"""
Resource Monitoring Dashboard
This script creates a dashboard to monitor resource usage and system health
"""
import os
import sys
import time
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime, timedelta
import psutil
import GPUtil
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import *

def create_resource_dashboard():
    """
    Create an interactive dashboard for monitoring resources
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('CPU Usage', 'Memory Usage', 'Disk Usage', 'Model Performance'),
        specs=[[{"type": "scatter"}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Monitor for a short period to collect data
    timestamps = []
    cpu_data = []
    memory_data = []
    disk_data = []
    
    print("Collecting resource data for dashboard...")
    for i in range(10):  # Collect 10 data points
        timestamps.append(datetime.now())
        
        # Get system resources
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        cpu_data.append(cpu_percent)
        memory_data.append(memory.percent)
        disk_data.append(disk.percent)
        
        print(f"Data point {i+1}/10 collected")
        time.sleep(1)
    
    # Add traces
    fig.add_trace(
        go.Scatter(x=timestamps, y=cpu_data, mode='lines+markers', name='CPU %'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=timestamps, y=memory_data, mode='lines+markers', name='Memory %'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(x=timestamps, y=disk_data, mode='lines+markers', name='Disk %'),
        row=2, col=1
    )
    
    # For the model performance, we'll use mock data since we don't have live metrics
    # In a real system, this would connect to your model monitoring system
    mock_rmse = [0.85, 0.82, 0.79, 0.77, 0.75, 0.74, 0.72, 0.71, 0.70, 0.69]
    fig.add_trace(
        go.Scatter(x=timestamps, y=mock_rmse, mode='lines+markers', name='RMSE'),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=600,
        title_text="Delhi Air Pollution System - Resource & Performance Dashboard",
        showlegend=False
    )
    
    # Update axes
    fig.update_xaxes(title_text="Time", row=2, col=1)
    fig.update_xaxes(title_text="Time", row=2, col=2)
    fig.update_yaxes(title_text="Percentage", row=1, col=1)
    fig.update_yaxes(title_text="Percentage", row=1, col=2)
    fig.update_yaxes(title_text="Percentage", row=2, col=1)
    fig.update_yaxes(title_text="RMSE", row=2, col=2)
    
    # Show the dashboard
    fig.show()
    
    # Save the dashboard as an HTML file
    fig.write_html("resource_dashboard.html")
    print("Dashboard saved as resource_dashboard.html")


def create_model_performance_dashboard():
    """
    Create a dashboard showing model performance over time
    """
    # In a real implementation, this would load historical performance data
    # For now, we'll create mock data
    dates = pd.date_range(start='2023-01-01', periods=30, freq='D')
    
    # Mock performance data
    rmse_values = [0.85 - i*0.005 for i in range(30)]
    mae_values = [0.75 - i*0.003 for i in range(30)]
    model_versions = [f"v1.0.{i//5}" for i in range(30)]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates, 
        y=rmse_values,
        mode='lines+markers',
        name='RMSE',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=dates, 
        y=mae_values,
        mode='lines+markers',
        name='MAE',
        line=dict(color='red')
    ))
    
    # Add model version changes as annotations
    version_changes = []
    for i, (date, version) in enumerate(zip(dates, model_versions)):
        if i == 0 or version != model_versions[i-1]:
            version_changes.append(date)
    
    for date in version_changes:
        fig.add_vline(x=date, line_dash="dash", line_color="green", annotation_text="Model Update")
    
    fig.update_layout(
        title='Model Performance Over Time',
        xaxis_title='Date',
        yaxis_title='Error',
        hovermode='x unified'
    )
    
    fig.show()
    fig.write_html("model_performance_dashboard.html")
    print("Model performance dashboard saved as model_performance_dashboard.html")


def main():
    """
    Main function for the monitoring dashboard
    """
    print("Creating resource and performance dashboards...")
    
    # Create resource dashboard
    create_resource_dashboard()
    
    # Create model performance dashboard
    create_model_performance_dashboard()
    
    print("Dashboards created successfully!")


if __name__ == "__main__":
    main()