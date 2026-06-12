import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Sample Dataset Creation
def load_data():
    movies_data = {
        'movie_id': [1, 2, 3, 4, 5, 6, 7, 8],
        'title': [
            'The Dark Knight', 
            'Inception', 
            'Interstellar', 
            'The Notebook', 
            'A Walk to Remember', 
            'The Conjuring', 
            'Insidious',
            'The Avengers'
        ],
        'genres': [
            'Action Dark Theme Thriller Superhero',
            'Sci-Fi Thriller Psychological Mind-bending',
            'Sci-Fi Space Adventure Drama',
            'Romance Drama Emotional Love',
            'Romance Drama Sweet Tearjerker',
            'Horror Supernatural Thriller Scary',
            'Horror Supernatural Mystery Thriller',
            'Action Sci-Fi Superhero Adventure'
        ]
    }
    return pd.DataFrame(movies_data)

# 2. Content-Based Recommendation Engine
def get_recommendations(movie_title, df):
    df['title_lower'] = df['title'].str.lower()
    target_title = movie_title.lower().strip()
    
    if target_title not in df['title_lower'].values:
        return None
        
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['genres'])
    
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    idx = df[df['title_lower'] == target_title].index[0]
    
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    recommended_indices = [i[0] for i in sim_scores if i[0] != idx][:3]
    
    return df['title'].iloc[recommended_indices].tolist()

# 3. Interactive Execution Engine
def start_app():
    df = load_data()
    print("==============================================")
    print("🎬 Content-Based Movie Recommendation System 🎬")
    print("==============================================")
    print("\nAvailable Movies in Catalog:")
    for title in df['title']:
        print(f" - {title}")
        
    while True:
        user_choice = input("\nEnter a movie name to get recommendations (or type 'exit'): ").strip()
        
        if user_choice.lower() in ['exit', 'quit']:
            print("\nShutting down engine. Happy watching!")
            break
            
        recommendations = get_recommendations(user_choice, df)
        
        if recommendations:
            print(f"\n🎯 Because you watched '{user_choice}', you might also like:")
            for i, movie in enumerate(recommendations, 1):
                print(f"  {i}. {movie}")
        else:
            print("❌ Movie not found in catalog! Please verify capitalization or select from list.")

if __name__ == "__main__":
    start_app()
