def hybrid_recommend(movie_name, collab_func, content_func):
    collab = collab_func(movie_name)
    content = content_func(movie_name)

    return list(collab.index) + list(content.index)