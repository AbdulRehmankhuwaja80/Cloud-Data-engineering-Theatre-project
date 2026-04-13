import streamlit as st
import joblib
import pandas as pd

# Load data
data = pd.read_csv("data/processed_data.csv")

# Load models
collab_model = joblib.load("models/collab_model.pkl")
content_model = joblib.load("models/content_model.pkl")

st.title("🎬 Netflix Recommendation System")

movie_list = data['title'].unique()
selected_movie = st.selectbox("Choose a movie", movie_list)

if st.button("Recommend"):

    # Convert to DataFrame (same as before)
    import pandas as pd

    similarity_df = pd.DataFrame(
        collab_model,
        index=data['title'].unique(),
        columns=data['title'].unique()
    )

    results = similarity_df[selected_movie].sort_values(ascending=False)[1:6]

    for movie, score in results.items():
        st.write(f"🎥 {movie}")