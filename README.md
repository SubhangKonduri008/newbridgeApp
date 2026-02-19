# Bridge Condition AI App

A mobile-friendly web application that predicts bridge conditions using a CatBoost machine learning model trained on bridge inspection data.

## Features
- **AI Prediction**: Predicts if a bridge is in Good, Fair, or Poor condition based on Year Built, Reconstruction, Traffic, and Dimensions.
- **Model**: Uses a high-accuracy CatBoost Classifier (~79% accuracy).
- **Location Services**: "Find Local Authorities" button uses Geolocation to help users find support.
- **Modern UI**: Dark-mode, responsive design.

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the application:
    ```bash
    run_app.bat
    ```
    Or manually:
    ```bash
    uvicorn backend.main:app --host 0.0.0.0 --port 8000
    ```

## Project Structure
- `backend/`: FastAPI server and model artifacts.
- `frontend/`: HTML/CSS/JS for the client.
- `train_model.py`: Script to retrain the model.
