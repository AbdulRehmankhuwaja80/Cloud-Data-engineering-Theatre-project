from load_data import load_data
from collaborative import build_collaborative_model
from content_based import build_content_model
import joblib
import os

def run_pipeline():
    print("🚀 Pipeline started...")

    # Load data
    data = load_data()

    # Basic cleaning
    data = data.dropna()
    data = data[data['rating'] >= 3]

    # Save cleaned data
    data.to_csv("data/processed_data.csv", index=False)

    # Build models
    user_movie_matrix, similarity_matrix = build_collaborative_model(data)
    content_sim_df = build_content_model(data)

    # Create models folder if not exists
    os.makedirs("models", exist_ok=True)

    # Save models
    joblib.dump(similarity_matrix, "models/collab_model.pkl")
    joblib.dump(content_sim_df, "models/content_model.pkl")

    print("✅ Pipeline completed & models saved!")

if __name__ == "__main__":
    run_pipeline()