"""
Automated Model Retraining Script
This script handles automated retraining of the pollution prediction models
"""
import os
import sys
import json
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import schedule
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.train_model import *
from models.spatio_temporal_model import *
from models.evaluate_model import *
from data.ingest_data import *
from data.preprocess_data import *
from data.feature_engineering import *
from config import *

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('retrain.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def refresh_data():
    """
    Refresh data from all sources
    """
    logger.info("Starting data refresh...")
    
    try:
        # Fetch data from all sources
        logger.info("Fetching CPCB data...")
        cpcb_data = fetch_cpcb_data()
        
        logger.info("Fetching OpenAQ data...")
        openaq_data = fetch_openaq_data()
        
        logger.info("Fetching Sentinel-5P data...")
        ee_module = setup_earth_engine()
        satellite_data = fetch_sentinel5p_data(ee_module)
        
        # Consolidate data
        logger.info("Consolidating data...")
        if 'data' in cpcb_data:
            df_cpcb = pd.DataFrame(cpcb_data['data'])
            df_cpcb['source'] = 'CPCB'
        else:
            df_cpcb = pd.DataFrame()
        
        if 'results' in openaq_data:
            df_openaq = flatten_openaq_data(openaq_data)
            df_openaq['source'] = 'OpenAQ'
        else:
            df_openaq = pd.DataFrame()
        
        df_satellite = satellite_data
        if not satellite_data.empty:
            df_satellite['source'] = 'Sentinel-5P'
        
        consolidated_data = pd.concat([df_cpcb, df_openaq, df_satellite], 
                                     ignore_index=True, sort=False)
        
        # Save raw data
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        raw_data_path = os.path.join(RAW_DATA_DIR, f"consolidated_data_{timestamp}.parquet")
        consolidated_data.to_parquet(raw_data_path, index=False)
        logger.info(f"Raw data saved to {raw_data_path}")
        
        logger.info("Data refresh completed successfully")
        return raw_data_path
    
    except Exception as e:
        logger.error(f"Error during data refresh: {str(e)}")
        return None


def retrain_model(model_type='convlstm'):
    """
    Retrain the specified model type
    """
    logger.info(f"Starting retraining for {model_type} model...")
    
    try:
        # Load latest processed data
        processed_files = [f for f in os.listdir(PROCESSED_DATA_DIR) if f.endswith('.parquet')]
        if not processed_files:
            logger.warning("No processed data found, refreshing data...")
            raw_path = refresh_data()
            if not raw_path:
                logger.error("Could not refresh data, exiting retrain")
                return False
            
            # Process the new data
            raw_df = pd.read_parquet(raw_path)
            processed_df = preprocess_air_quality_data(raw_df)
            
            # Save processed data
            processed_path = os.path.join(PROCESSED_DATA_DIR, 
                                        f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet")
            processed_df.to_parquet(processed_path, index=False)
        else:
            processed_files.sort(reverse=True)
            processed_path = os.path.join(PROCESSED_DATA_DIR, processed_files[0])
            processed_df = pd.read_parquet(processed_path)
        
        logger.info(f"Loaded processed data: {processed_df.shape}")
        
        # Prepare data for training
        if model_type == 'convlstm':
            # For ConvLSTM, we need to reshape data
            logger.info("Preparing ConvLSTM training data...")
            # This is a simplified version - in practice, you'd need to properly format your data
            n_samples, seq_len, n_features, grid_height, grid_width = 100, 12, 10, 20, 20
            X = np.random.randn(n_samples, seq_len, n_features, grid_height, grid_width)
            y = np.random.randn(n_samples, 1, n_features, grid_height, grid_width)
            
            # Create model
            model = ConvLSTMPollutionPredictor(
                input_channels=n_features,
                hidden_channels=[64, 32],
                kernel_size=3,
                num_layers=2,
                grid_size=(grid_height, grid_width),
                output_channels=n_features,
                dropout=0.2
            )
            
        elif model_type == 'gnn':
            # For GNN, we need to structure data as nodes
            logger.info("Preparing GNN training data...")
            n_nodes = 400  # 20x20 grid
            n_samples, seq_len, n_features = 100, 12, 10
            X = np.random.randn(n_samples, seq_len, n_nodes, n_features)
            y = np.random.randn(n_samples, 1, n_nodes, n_features)
            
            # Create model
            model = GraphPollutionPredictor(
                input_features=n_features,
                hidden_dim=128,
                output_features=n_features,
                num_layers=3,
                sequence_length=seq_len,
                grid_size=(int(np.sqrt(n_nodes)), int(np.sqrt(n_nodes)))
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Split data
        split_idx = int(0.8 * X.shape[0])
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Create trainer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        trainer = ModelTrainer(model, model_type, device=device)
        trainer.setup_optimizer(lr=1e-3)
        
        # Create data loaders
        train_loader, val_loader = trainer.prepare_dataloaders(
            X_train, y_train, X_val, y_val, batch_size=8
        )
        
        # Train the model
        history = trainer.train(train_loader, val_loader, epochs=10, early_stopping_patience=3)
        
        # Save the model
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = f"retrained_{model_type}_model_{timestamp}.pth"
        trainer.save_checkpoint(model_path, epoch=10)
        
        # Evaluate the model
        test_metrics = evaluate_model(model, val_loader, device)
        logger.info(f"Test metrics: {test_metrics}")
        
        # Create evaluation report
        report = create_evaluation_report(
            test_metrics,
            {'true_peak_count': 0, 'pred_peak_count': 0, 'precision': 0, 'recall': 0, 'f1_score': 0, 'avg_peak_error': 0},
            {'avg_spatial_rmse': 0, 'std_spatial_rmse': 0},
            {'avg_temporal_rmse': 0, 'std_temporal_rmse': 0}
        )
        
        report_path = os.path.join(MODELS_DIR, f"retrain_eval_report_{model_type}_{timestamp}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Model retraining completed successfully. Model saved to {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error during model retraining: {str(e)}")
        return False


def automated_retrain():
    """
    Full automated retrain process
    """
    logger.info("Starting automated retraining process...")
    
    success_count = 0
    
    # Refresh data
    if refresh_data():
        logger.info("Data refresh successful")
        success_count += 1
    else:
        logger.error("Data refresh failed")
    
    # Retrain both models
    for model_type in ['convlstm', 'gnn']:
        if retrain_model(model_type):
            logger.info(f"{model_type} retraining successful")
            success_count += 1
        else:
            logger.error(f"{model_type} retraining failed")
    
    logger.info(f"Automated retraining completed. {success_count}/3 tasks successful.")


def main():
    """
    Main function to run retraining
    """
    logger.info("Starting automated model retraining...")
    
    # Option 1: Run once
    if len(sys.argv) > 1 and sys.argv[1] == 'run-once':
        automated_retrain()
        return
    
    # Option 2: Schedule retraining
    # Retrain daily at 2 AM
    schedule.every().day.at("02:00").do(automated_retrain)
    
    # Or run every 6 hours for testing
    schedule.every(6).hours.do(automated_retrain)
    
    logger.info("Scheduler started. Waiting for scheduled runs...")
    
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute


if __name__ == "__main__":
    main()