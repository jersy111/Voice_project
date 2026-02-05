from sklearn.metrics.pairwise import cosine_similarity

def cosine_similarity_score(f1, f2):
    return cosine_similarity([f1], [f2])[0][0]
