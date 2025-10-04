# Delhi Air Pollution Grid - Maintenance Guide

## Overview
This document outlines the maintenance procedures for the Delhi Air Pollution Grid system. It covers monitoring, retraining, and operational maintenance tasks required to keep the system running effectively.

## Table of Contents
1. [System Monitoring](#system-monitoring)
2. [Data Quality Management](#data-quality-management)
3. [Model Retraining](#model-retraining)
4. [Performance Monitoring](#performance-monitoring)
5. [Resource Management](#resource-management)
6. [Troubleshooting](#troubleshooting)
7. [Backup and Recovery](#backup-and-recovery)
8. [Documentation Standards](#documentation-standards)

## System Monitoring

### Resource Monitoring
The system includes automated resource monitoring that tracks:

- CPU utilization (alert > 80%)
- Memory usage (alert > 85%)
- Disk space (alert > 90%)
- GPU utilization (if applicable)
- Network connectivity

### Running the Maintenance Script
```bash
# Generate a maintenance report
python models/maintenance.py report

# Check if model retraining is needed
python models/maintenance.py update-check

# Clean up old files
python models/maintenance.py cleanup

# Start continuous monitoring
python models/maintenance.py monitor
```

### Monitoring Dashboard
The system includes visualization dashboards:
- Resource usage dashboard: `resource_dashboard.html`
- Model performance dashboard: `model_performance_dashboard.html`

## Data Quality Management

### Data Validation
- Verify data completeness and consistency
- Check for outliers and anomalies
- Validate geographic coordinates are within Delhi boundaries
- Monitor data freshness (should be updated regularly)

### Automated Data Quality Checks
The system performs automated checks:
- Missing value detection
- Range validation for pollutant levels
- Temporal consistency verification
- Geographic validation

## Model Retraining

### Retraining Schedule
Models are automatically retrained:
- Daily at 2:00 AM UTC
- When model performance degrades beyond threshold
- When new significant data becomes available

### Retraining Process
1. Fetch latest data from all sources
2. Preprocess and feature engineer new data
3. Train both ConvLSTM and GNN models
4. Evaluate model performance
5. Deploy best performing model
6. Update evaluation reports

### Running Manual Retraining
```bash
python models/retrain_model.py run-once
```

### Model Versioning
- Models are saved with timestamps: `model_type_yyyymmdd_hhmmss.pth`
- Evaluation reports are stored with corresponding timestamps
- Previous models are kept for comparison

## Performance Monitoring

### Key Metrics
Track these metrics to ensure system health:

- **Prediction Accuracy**: RMSE, MAE, MAPE for each pollutant
- **Model Confidence**: Average confidence scores for predictions
- **Response Time**: API response times for each endpoint
- **Data Freshness**: Time since last data update
- **System Availability**: Uptime percentage

### Alerting System
Automated alerts are triggered when:
- Model performance drops more than 10% from baseline
- API response time exceeds 5 seconds
- Data hasn't been updated in more than 2 hours
- Resource utilization exceeds thresholds

## Resource Management

### Storage Management
- Raw data is cleaned up after 30 days if no longer needed
- Processed data is retained for 6 months
- Model checkpoints are kept for the last 10 versions
- Logs are rotated and old logs are cleaned up

### Compute Optimization
- Models run on CPU by default, GPU used during training
- Batch processing is used for data pipeline
- Caching is implemented for frequent API calls

### Running Resource Cleanup
```bash
python models/maintenance.py cleanup
```

## Troubleshooting

### Common Issues and Solutions

#### API Not Responding
1. Check if the API server is running: `ps aux | grep uvicorn`
2. Check logs in `retrain.log`
3. Verify port 8000 is not blocked: `netstat -an | grep 8000`
4. Restart the service if needed

#### Data Pipeline Failures
1. Check API keys for data sources
2. Verify network connectivity to external services
3. Check disk space: `df -h`
4. Review error logs in `logs/` directory

#### Model Performance Degradation
1. Check if environmental conditions have changed significantly
2. Verify training data quality and recent trends
3. Run model evaluation: `python models/evaluate_model.py`
4. Consider manual retraining with new data

#### Frontend Not Loading
1. Verify backend API is running and accessible
2. Check CORS settings
3. Verify environment variables are set correctly
4. Check browser developer console for errors

### Debug Commands
```bash
# Check system resources
python models/maintenance.py report

# Check data quality
python models/maintenance.py data-check

# Run health check on API
curl -X GET http://localhost:8000/health

# Check model performance
curl -X GET http://localhost:8000/api/v1/stats
```

## Backup and Recovery

### Backup Strategy
1. **Code Backup**: Automatically backed up via Git
2. **Model Backup**: Versioned model checkpoints saved
3. **Data Backup**: Processed data backed up daily
4. **Configuration Backup**: Environment configurations versioned

### Recovery Procedures
In case of system failure:
1. Restore code from Git repository
2. Recover models from latest checkpoint
3. Reload data pipeline from backup
4. Restart services in order: database → backend → frontend

## Documentation Standards

### Code Documentation
- All functions must have docstrings explaining parameters and return values
- API endpoints must have clear OpenAPI documentation
- Model architectures must be documented with diagrams
- Data processing pipelines must be documented step-by-step

### Notebook Documentation
- Each notebook should have a clear objective
- Steps should be clearly explained
- Results and findings should be documented
- Conclusions and next steps should be stated

### Maintenance Records
- All manual maintenance actions should be logged
- Model performance changes should be recorded
- Data quality issues should be documented
- System updates and changes should be tracked

## Operational Procedures

### Daily Operations
- Monitor system health reports
- Check for new data and processing status
- Review model performance metrics
- Verify API connectivity

### Weekly Operations
- Analyze trends in system performance
- Review error logs and fix recurring issues
- Update model performance reports
- Check resource usage patterns

### Monthly Operations
- Comprehensive system performance review
- Data quality audit
- Model performance benchmarking
- Documentation update and review

## Security Considerations

### API Security
- Use environment variables for API keys
- Implement rate limiting
- Validate all input data
- Use HTTPS for all connections

### Data Security
- Anonymize personal data if present
- Secure data transmission
- Regular security updates
- Access control for sensitive endpoints

## Contact Information
For system maintenance issues:
- Primary: [maintainer email]
- Secondary: [backup contact]
- Emergency: [emergency contact]

## Revision History
- v1.0.0: Initial maintenance guide
- v1.1.0: Added monitoring dashboard information
- v1.2.0: Included automated retraining procedures