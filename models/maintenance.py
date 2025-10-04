"""
Maintenance and Monitoring Script
This script handles monitoring system health, resource usage, and data quality
"""
import os
import sys
import psutil
import GPUtil
import logging
import json
import time
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import *

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('maintenance.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def get_system_resources():
    """
    Get system resource usage
    """
    cpu_percent = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    
    # Get GPU usage if available
    gpu_info = []
    gpus = GPUtil.getGPUs()
    for gpu in gpus:
        gpu_info.append({
            'id': gpu.id,
            'name': gpu.name,
            'load': gpu.load * 100,
            'memory_used': gpu.memoryUsed,
            'memory_total': gpu.memoryTotal
        })
    
    return {
        'timestamp': datetime.now().isoformat(),
        'cpu_percent': cpu_percent,
        'memory_percent': memory.percent,
        'memory_available_gb': memory.available / (1024**3),
        'disk_percent': disk.percent,
        'disk_free_gb': disk.free / (1024**3),
        'gpus': gpu_info
    }


def check_data_quality():
    """
    Check the quality of data in the system
    """
    logger.info("Checking data quality...")
    
    data_stats = {
        'raw_data': {},
        'processed_data': {},
        'model_performance': {}
    }
    
    # Check raw data directory
    raw_dir = Path(RAW_DATA_DIR)
    if raw_dir.exists():
        raw_files = list(raw_dir.glob('*'))
        data_stats['raw_data'] = {
            'file_count': len(raw_files),
            'total_size_mb': sum(f.stat().st_size for f in raw_files) / (1024 * 1024),
            'latest_file': max(raw_files, key=lambda x: x.stat().st_mtime).name if raw_files else None
        }
    
    # Check processed data directory
    processed_dir = Path(PROCESSED_DATA_DIR)
    if processed_dir.exists():
        processed_files = list(processed_dir.glob('*'))
        data_stats['processed_data'] = {
            'file_count': len(processed_files),
            'total_size_mb': sum(f.stat().st_size for f in processed_files) / (1024 * 1024),
            'latest_file': max(processed_files, key=lambda x: x.stat().st_mtime).name if processed_files else None
        }
    
    # Check model evaluation reports
    models_dir = Path(MODELS_DIR)
    eval_reports = list(models_dir.glob('evaluation_reports/*.json'))
    if eval_reports:
        latest_report = max(eval_reports, key=lambda x: x.stat().st_mtime)
        try:
            with open(latest_report, 'r') as f:
                report_data = json.load(f)
            
            data_stats['model_performance'] = {
                'latest_evaluation': report_data.get('timestamp'),
                'overall_metrics': report_data.get('overall_metrics', {}),
                'latest_report_file': latest_report.name
            }
        except Exception as e:
            logger.error(f"Error reading evaluation report: {e}")
    
    return data_stats


def check_models():
    """
    Check model files and their status
    """
    logger.info("Checking models...")
    
    models_dir = Path(MODELS_DIR)
    model_files = list(models_dir.glob('*.pth'))
    
    model_info = []
    for model_file in model_files:
        try:
            # Get file modification time
            mod_time = datetime.fromtimestamp(model_file.stat().st_mtime)
            
            model_info.append({
                'name': model_file.name,
                'size_mb': model_file.stat().st_size / (1024 * 1024),
                'modified': mod_time.isoformat()
            })
        except Exception as e:
            logger.error(f"Error getting info for {model_file}: {e}")
    
    return model_info


def generate_maintenance_report():
    """
    Generate comprehensive maintenance report
    """
    logger.info("Generating maintenance report...")
    
    report = {
        'report_generated': datetime.now().isoformat(),
        'system_resources': get_system_resources(),
        'data_quality': check_data_quality(),
        'models': check_models()
    }
    
    # Save report
    report_dir = Path(MODELS_DIR) / 'maintenance_reports'
    report_dir.mkdir(exist_ok=True)
    
    report_filename = f"maintenance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path = report_dir / report_filename
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"Maintenance report saved to {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("MAINTENANCE REPORT SUMMARY")
    print("="*60)
    
    resources = report['system_resources']
    print(f"\nSystem Resources:")
    print(f"  CPU Usage: {resources['cpu_percent']}%")
    print(f"  Memory Usage: {resources['memory_percent']}%")
    print(f"  Available Memory: {resources['memory_available_gb']:.2f} GB")
    print(f"  Disk Usage: {resources['disk_percent']}%")
    print(f"  Free Disk Space: {resources['disk_free_gb']:.2f} GB")
    
    if resources['gpus']:
        print(f"  GPU Usage: {resources['gpus'][0]['load']:.1f}%")
    
    data_quality = report['data_quality']
    print(f"\nData Quality:")
    print(f"  Raw Data Files: {data_quality['raw_data'].get('file_count', 0)}")
    print(f"  Processed Data Files: {data_quality['processed_data'].get('file_count', 0)}")
    
    models = report['models']
    print(f"\nModels: {len(models)} registered")
    for model in models[:5]:  # Show first 5 models
        print(f"  - {model['name'][:50]}... ({model['size_mb']:.2f} MB, {model['modified']})")
    if len(models) > 5:
        print(f"  ... and {len(models) - 5} more")
    
    print(f"\nReport saved to: {report_path}")
    print("="*60)
    
    return report


def monitor_system():
    """
    Continuous monitoring function
    """
    logger.info("Starting system monitoring...")
    
    try:
        while True:
            # Generate report
            generate_maintenance_report()
            
            # Check for potential issues
            resources = get_system_resources()
            
            issues = []
            if resources['cpu_percent'] > 80:
                issues.append(f"High CPU usage: {resources['cpu_percent']}%")
            if resources['memory_percent'] > 85:
                issues.append(f"High memory usage: {resources['memory_percent']}%")
            if resources['disk_percent'] > 90:
                issues.append(f"High disk usage: {resources['disk_percent']}%")
            
            if issues:
                logger.warning(f"System issues detected: {', '.join(issues)}")
            
            # Wait before next check (daily)
            time.sleep(24 * 3600)  # 24 hours
            
    except KeyboardInterrupt:
        logger.info("Monitoring stopped by user")


def check_for_updates():
    """
    Check if models or data need updating based on age
    """
    logger.info("Checking for updates needed...")
    
    # Check if latest model is older than 7 days
    models_dir = Path(MODELS_DIR)
    model_files = list(models_dir.glob('*.pth'))
    
    if model_files:
        latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
        model_age = datetime.now() - datetime.fromtimestamp(latest_model.stat().st_mtime)
        
        if model_age > timedelta(days=7):
            logger.info(f"Model {latest_model.name} is {model_age.days} days old. Consider retraining.")
            return True
        else:
            logger.info(f"Model {latest_model.name} is {model_age.days} days old. No immediate update needed.")
            return False
    else:
        logger.warning("No models found. Training needed.")
        return True


def cleanup_old_files():
    """
    Clean up old temporary files and logs
    """
    logger.info("Cleaning up old files...")
    
    # Remove files older than 30 days
    cutoff_date = datetime.now() - timedelta(days=30)
    
    for directory in [Path(RAW_DATA_DIR), Path(PROCESSED_DATA_DIR), Path(MODELS_DIR)]:
        if directory.exists():
            for file_path in directory.iterdir():
                if file_path.is_file():
                    mod_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                    if mod_time < cutoff_date:
                        try:
                            file_path.unlink()
                            logger.info(f"Deleted old file: {file_path}")
                        except Exception as e:
                            logger.error(f"Error deleting {file_path}: {e}")


def main():
    """
    Main function for maintenance operations
    """
    logger.info("Starting maintenance operations...")
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == 'report':
            # Generate one-time report
            generate_maintenance_report()
        elif sys.argv[1] == 'update-check':
            # Check if updates are needed
            update_needed = check_for_updates()
            print(f"Update needed: {update_needed}")
        elif sys.argv[1] == 'cleanup':
            # Clean up old files
            cleanup_old_files()
        elif sys.argv[1] == 'monitor':
            # Start continuous monitoring
            monitor_system()
        else:
            print("Usage: python maintenance.py [report|update-check|cleanup|monitor]")
    else:
        # Default: generate report
        generate_maintenance_report()


if __name__ == "__main__":
    main()