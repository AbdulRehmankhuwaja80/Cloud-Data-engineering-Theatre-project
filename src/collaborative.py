from sklearn.metrics.pairwise import cosine_similarity

def build_collaborative_model(data):
    user_movie_matrix = data.pivot_table(index='userId', columns='title', values='rating')
    user_movie_matrix_filled = user_movie_matrix.fillna(0)

    similarity_matrix = cosine_similarity(user_movie_matrix_filled.T)

    return user_movie_matrix, similarity_matrix


def recommend_movies(movie_name, user_movie_matrix, similarity_matrix, num=5):
    import pandas as pd

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns
    )

    similar_scores = similarity_df[movie_name].sort_values(ascending=False)
    return similar_scores.iloc[1:num+1]