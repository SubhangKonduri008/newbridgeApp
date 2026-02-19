import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

# Configuration
CSV_PATH = "MA25-CRC2026.csv"
MODEL_PATH = "backend/model_rf.pkl" # Keep same name for compatibility or change to model_cb.pkl? Let's use model_rf.pkl to avoid changing backend for now, or updating backend is better. 
# actually, backend expects an object with .predict(). CatBoost has .predict().
# But let's verify if I should rename it. The user might want clarity.
# I will output to "backend/model_catboost.pkl" and update backend.

MODEL_PATH = "backend/model_catboost.pkl"
FEATURE_NAMES_PATH = "backend/feature_names.pkl"

def safe_get(df, name, fallbacks=None):
    if name in df.columns:
        return df[name]
    if fallbacks:
        for fb in fallbacks:
            if fb in df.columns:
                return df[fb]
    return None

def ensure_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Age_027
    if "Age_027" not in df.columns:
        yr_built = safe_get(df, "YEAR_BUILT_027", ["YEAR_BUILT", "YEARBUILT_027"])
        if yr_built is not None:
            df["Age_027"] = 2025 - pd.to_numeric(yr_built, errors="coerce")
            
    # Age_Reconstructed_106
    if "Age_Reconstructed_106" not in df.columns:
        yr_recon = safe_get(df, "YEAR_RECONSTRUCTED_106", ["YEAR_RECONSTRUCTED","RECON_YEAR_106"])
        if yr_recon is not None:
            y = pd.to_numeric(yr_recon, errors="coerce").fillna(0).astype(int)
            df["Age_Reconstructed_106"] = np.where(y > 0, 2025 - y, df.get("Age_027", np.nan))

    # M&O_021&022 = concat of maintenance + owner (categorical)
    if "M&O_021&022" not in df.columns:
        maint = safe_get(df, "MAINTENANCE_021", ["MAINTENANCE","MAINT_021"])
        owner = safe_get(df, "OWNER_022", ["OWNER","OWNER_CODE_022"])
        if maint is not None and owner is not None:
            df["M&O_021&022"] = maint.astype(str).str.strip() + "_" + owner.astype(str).str.strip()

    # Effective_Width_052&032
    if "Effective_Width_052&032" not in df.columns:
        deck_w = safe_get(df, "DECK_WIDTH_MT_052", ["DECK_WIDTH_052","DECK_WIDTH_MT"])
        appr_w = safe_get(df, "APPR_WIDTH_MT_032", ["APPROACH_WIDTH_MT_032","APPROACH_WIDTH_MT"])
        if deck_w is not None and appr_w is not None:
            deck_w = pd.to_numeric(deck_w, errors="coerce").fillna(0.0)
            appr_w = pd.to_numeric(appr_w, errors="coerce")
            df["Effective_Width_052&032"] = np.where(deck_w > 0, deck_w, appr_w)
            
    return df

def train():
    print("Loading data...")
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH, low_memory=False)

    # Basic cleanup
    df.columns = [c.strip() for c in df.columns]
    df = ensure_derived_columns(df)
    
    # Target
    TARGET_COL = "BRIDGE_CONDITION"
    valid_labels = {"G", "F", "P"}
    df = df[df[TARGET_COL].isin(valid_labels)].copy()
    y = df[TARGET_COL]

    # Features (ALL base features from original script)
    BASE_CATEGORICAL = [
        "SERVICE_LEVEL_005C","BASE_HWY_NETWORK_012","M&O_021&022","FUNCTIONAL_CLASS_026",
        "DESIGN_LOAD_031","HISTORY_037","SERVICE_ON_042A","SERVICE_UND_042B",
        "STRUCTURE_KIND_043A","STRUCTURE_TYPE_043B","DECK_STRUCTURE_TYPE_107",
        "SURFACE_TYPE_108A","MEMBRANE_TYPE_108B","DECK_PROTECTION_108C",
    ]

    BASE_NUMERIC = [
        "Age_027","Age_Reconstructed_106","TRAFFIC_LANES_ON_028A","TRAFFIC_LANES_UND_028B",
        "ADT_029","DEGREES_SKEW_034","MAIN_UNIT_SPANS_045","APPR_SPANS_046",
        "MAX_SPAN_LEN_MT_048","STRUCTURE_LEN_MT_049","ROADWAY_WIDTH_MT_051",
        "Effective_Width_052&032","PERCENT_ADT_TRUCK_109",
    ]
    
    # Select available columns
    available_cat = [c for c in BASE_CATEGORICAL if c in df.columns]
    available_num = [c for c in BASE_NUMERIC if c in df.columns]
    
    print(f"Using {len(available_cat)} categorical and {len(available_num)} numeric features.")
    
    X = df[available_cat + available_num].copy()
    
    # CatBoost Specific Preprocessing
    # 1. Fill NaNs in Categorical with "Missing" and cast to string
    for c in available_cat:
        X[c] = X[c].fillna("Missing").astype(str)
        
    # 2. Fill NaNs in Numeric with Median (or keep nan if CatBoost handles it well, but median is safer for consistency)
    for c in available_num:
        X[c] = pd.to_numeric(X[c], errors='coerce').fillna(X[c].median())

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train CatBoost
    print("Training CatBoost model...")
    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="TotalF1",
        iterations=800, 
        depth=6, 
        learning_rate=0.05,
        random_state=42, 
        verbose=100,
        cat_features=available_cat
    )
    
    model.fit(X_train, y_train, eval_set=(X_test, y_test))
    
    print("Model score (Accuracy): %.3f" % model.score(X_test, y_test))

    # Feature Importance
    print("\nFeature Importances:")
    feature_importances = model.get_feature_importance()
    feature_names = X.columns
    fi_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importances})
    fi_df = fi_df.sort_values(by='importance', ascending=False)
    print(fi_df.head(10))
    
    # Save Model
    os.makedirs("backend", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # Save Metadata including top features for frontend suggestion
    metadata = {
        "numeric": available_num,
        "categorical": available_cat,
        "top_features": fi_df.head(10)['feature'].tolist(),
        "defaults": X.median(numeric_only=True).to_dict() # Provide defaults for numeric
    }
    # Add categorical modes for defaults
    for c in available_cat:
        metadata["defaults"][c] = X[c].mode()[0]
        
    joblib.dump(metadata, FEATURE_NAMES_PATH)
    print(f"Metadata saved to {FEATURE_NAMES_PATH}")

if __name__ == "__main__":
    train()
