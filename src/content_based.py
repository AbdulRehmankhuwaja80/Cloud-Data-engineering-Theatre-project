from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

def build_content_model(data):
    movies = data[['title', 'genres']].drop_duplicates()
    genre_matrix = movies['genres'].str.get_dummies(sep='|')

    similarity = cosine_similarity(genre_matrix)

    return pd.DataFrame(similarity, index=movies['title'], columns=movies['title'])


def content_recommend(movie_name, sim_df, num=5):
    similar = sim_df[movie_name].sort_values(ascending=False)
    return similar.iloc[1:num+1]