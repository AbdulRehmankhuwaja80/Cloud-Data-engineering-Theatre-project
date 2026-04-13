from load_data import load_data
from collaborative import build_collaborative_model, recommend_movies
from content_based import build_content_model, content_recommend

# Load data
data = load_data()

# Build models
user_movie_matrix, similarity_matrix = build_collaborative_model(data)
content_sim_df = build_content_model(data)

# Test recommendation
print("Collaborative Filtering:")
print(recommend_movies("Toy Story (1995)", user_movie_matrix, similarity_matrix))

print("\nContent-Based:")
print(content_recommend("Toy Story (1995)", content_sim_df))