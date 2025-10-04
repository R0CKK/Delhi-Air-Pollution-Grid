# Delhi Air Pollution Grid - AI Model

## Deployment Instructions

This project can be deployed using various platforms. Here are the instructions for different deployment options:

## 1. Using Docker (Recommended)

### Prerequisites
- Docker installed
- Docker Compose installed

### Steps
1. Clone the repository:
```bash
git clone <repository-url>
cd Delhi-Air-Pollution-Grid
```

2. Build and run the services:
```bash
docker-compose up --build
```

3. Access the applications:
- Backend API: http://localhost:8000
- Frontend Dashboard: http://localhost:3000
- API Documentation: http://localhost:8000/docs

## 2. Deploy to Render

### Backend (FastAPI)
1. Create a new Web Service on Render
2. Connect your GitHub repository
3. Use the following settings:
   - Environment: Python
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn api.server:app --host 0.0.0.0 --port $PORT`

### Frontend (React)
1. Create a new Static Site on Render
2. Connect your GitHub repository
3. Set the build settings to point to the `frontend` directory

## 3. Deploy to Railway

1. Install Railway CLI:
```bash
npm install -g @railway/cli
```

2. Login to Railway:
```bash
railway login
```

3. Create a new project:
```bash
railway init
```

4. Deploy:
```bash
railway up
```

## 4. Deploy to Heroku

1. Install Heroku CLI
2. Login: `heroku login`
3. Create app: `heroku create <app-name>`
4. Set buildpacks:
```bash
heroku buildpacks:set heroku/python
heroku buildpacks:add --index 1 heroku/nodejs
```
5. Deploy: `git push heroku main`

## Environment Variables

The following environment variables should be set:

### Backend
```
API_HOST=0.0.0.0
API_PORT=8000
CPCB_API_KEY=your_cpcb_api_key
OPENAQ_API_KEY=your_openaq_api_key
GOOGLE_EARTH_ENGINE_TOKEN=your_earth_engine_token
```

### Frontend
```
REACT_APP_API_URL=https://your-backend-url.onrender.com
```

## GitHub Actions for Automated Deployment

The project includes GitHub Actions workflows for automated deployment and testing. These workflows will:

1. Run tests on every push
2. Deploy to Render when changes are pushed to main branch
3. Schedule regular data refresh and model retraining

The workflow file is located at `.github/workflows/deploy.yml`.

## Scheduled Retraining

To set up automated retraining, you can use:

### Option 1: GitHub Actions Scheduled Workflow
Create a scheduled workflow in `.github/workflows/retrain.yml`:
```yaml
name: Retrain Model

on:
  schedule:
    # Run every day at 2 AM UTC
    - cron: '0 2 * * *'
  workflow_dispatch:

jobs:
  retrain:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - name: Setup Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Retrain model
      run: |
        python -m models.retrain_model
```

### Option 2: Using Cron (for self-hosted deployment)
Add to crontab:
```
# Run model retraining daily at 2 AM
0 2 * * * cd /path/to/project && python -m models.retrain_model
```

## Monitoring

The deployed application includes:
- Health check endpoint at `/health`
- API documentation at `/docs`
- Metrics endpoints for monitoring

## Data Pipeline

The system includes:
- Automated data collection from multiple sources
- Preprocessing pipeline
- Model retraining pipeline
- Data validation checks