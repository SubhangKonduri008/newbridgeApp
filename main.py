from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_catboost.pkl")
FEATURE_NAMES_PATH = "feature_names.pkl"

model = None
metadata = None

@app.on_event("startup")
def load_model():
    global model, metadata
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print(f"Model loaded from {MODEL_PATH}")
        else:
            print(f"Warning: Model not found at {MODEL_PATH}")
            
        meta_path = os.path.join(BASE_DIR, FEATURE_NAMES_PATH)
        if os.path.exists(meta_path):
            metadata = joblib.load(meta_path)
            print(f"Metadata loaded from {meta_path}")
    except Exception as e:
        print(f"Error loading model: {e}")

class BridgeData(BaseModel):
    year_built: int
    daily_traffic: float
    lanes_on: int
    structure_length: float
    roadway_width: float
    year_reconstructed: int = 0  # 0 means never reconstructed

    
@app.post("/predict")
def predict_condition(data: BridgeData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Construct input DataFrame from metadata defaults
        if metadata:
            # Start with defaults for all features
            input_dict = metadata["defaults"].copy()
            
            # Update with user inputs
            # Map user inputs to model features
            current_year = 2025
            
            # Age
            input_dict["Age_027"] = current_year - data.year_built
            
            # Age Reconstructed (Logic: if 0, use Age. If >0, use current - recon)
            if data.year_reconstructed > 0:
                input_dict["Age_Reconstructed_106"] = current_year - data.year_reconstructed
            else:
                input_dict["Age_Reconstructed_106"] = input_dict["Age_027"]
                
            input_dict["ADT_029"] = data.daily_traffic
            input_dict["TRAFFIC_LANES_ON_028A"] = data.lanes_on
            input_dict["STRUCTURE_LEN_MT_049"] = data.structure_length
            input_dict["ROADWAY_WIDTH_MT_051"] = data.roadway_width
            
            # Note: CatBoost expects specific column order if passed as array, or DataFrame with correct names.
            # We'll use DataFrame to be safe.
            all_cols = metadata["numeric"] + metadata["categorical"]
            
            # Create DataFrame with correct types
            df_input = pd.DataFrame([input_dict])
            
            # Reorder columns to match training EXACTLY (Categorical then Numeric)
            # This is critical for CatBoost if it uses index-based feature lookup
            train_cols = metadata["categorical"] + metadata["numeric"]
            # Ensure all columns exist (they should from defaults)
            # Fill missing with defaults just in case
            for c in train_cols:
                if c not in df_input.columns:
                    df_input[c] = metadata["defaults"].get(c, "Missing" if c in metadata["categorical"] else 0)
            
            df_input = df_input[train_cols]
            
            # Ensure categorical columns are strings (as expected by the model)
            for c in metadata["categorical"]:
                val = df_input[c]
                # robust conversion
                df_input[c] = val.astype(str)
                
            # Ensure numeric are float/int
            for c in metadata["numeric"]:
                df_input[c] = pd.to_numeric(df_input[c], errors='coerce').fillna(0)

            
        else:
            raise HTTPException(status_code=500, detail="Model metadata missing")

        # Predict
        # CatBoost .predict() returns an array of shape (n_samples, 1) or (n_samples,) depending on version
        prediction = model.predict(df_input)
        
        # Determine the scalar value
        if len(prediction.shape) > 1:
            pred_label = prediction[0][0]
        else:
            pred_label = prediction[0]
            
        mapping = {"G": "Good", "F": "Fair", "P": "Poor"}
        result = mapping.get(pred_label, pred_label)
        
        return {"condition": result, "raw": str(pred_label)}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/authorities")
def get_authorities(lat: float, lon: float):
    # Returns a search query URL for local authorities
    # Since we can't look up the exact number without an API
    query = f"local authorities bridge department near {lat},{lon}"
    search_url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
    
    # We can also return a generic emergency contact prompt
    return {
        "message": "Click to find local authorities",
        "search_url": search_url,
        "emergency": "911"
    }

# Mount frontend
# We assume the frontend folder is at ../frontend relative to this file
frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frontend"))
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")
else:
    print(f"Frontend not found at {frontend_path}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
