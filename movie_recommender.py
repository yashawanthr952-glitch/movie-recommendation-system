import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import re

class MovieRecommender:
    """
    An Advanced Multi-Modal Movie Recommendation System.
    Supports recommending based on a Movie, Free-Text Preferences, or a Hybrid approach.
    """
    def __init__(self):
        self.movies_df = None
        self.tfidf = None
        self.tfidf_matrix = None
        self.indices = None

    def load_data(self, movies_filepath, credits_filepath):
        """Loads and merges the movies and credits datasets."""
        print(f"Loading data...")
        movies = pd.read_csv(movies_filepath)
        credits = pd.read_csv(credits_filepath)
        self.movies_df = movies.merge(credits, on='title')
        return self.movies_df

    def _clean_name(self, name):
        """
        Removes spaces from names and converts to lowercase.
        Why? So 'Tom Hanks' becomes 'tomhanks'. 
        If we don't, the model will treat 'Tom Hanks' and 'Tom Cruise' as 50% similar just because they share 'Tom'.
        """
        if isinstance(name, str):
            return re.sub(r'\s+', '', name).lower()
        return ""

    def clean_and_prepare_data(self):
        """Prepares features and builds the 'tags' column."""
        print("Cleaning and preparing data...")
        
        # Fill missing text values
        features = ['genres', 'overview', 'keywords', 'cast', 'crew']
        for feature in features:
            if feature in self.movies_df.columns:
                self.movies_df[feature] = self.movies_df[feature].fillna('')
        
        # Extract meaningful words from JSON-like strings
        def extract_names(x):
            try:
                if isinstance(x, str) and x.startswith('['):
                    return [i['name'] for i in ast.literal_eval(x) if 'name' in i]
            except:
                pass
            return []

        # Extract genres and keywords (just take the words)
        for feature in ['genres', 'keywords']:
            self.movies_df[feature] = self.movies_df[feature].apply(extract_names)
            # Join back to string
            self.movies_df[feature] = self.movies_df[feature].apply(lambda x: " ".join(x).lower())

        # Extract Cast (Top 3 actors only to prevent noise)
        def extract_top_cast(x):
            try:
                if isinstance(x, str) and x.startswith('['):
                    cast_list = [i['name'] for i in ast.literal_eval(x) if 'name' in i]
                    # Apply our clean_name function and take top 3
                    return " ".join([self._clean_name(name) for name in cast_list[:3]])
            except:
                pass
            return ""
        self.movies_df['cast_tags'] = self.movies_df['cast'].apply(extract_top_cast)

        # Extract Director from Crew
        def extract_director(x):
            try:
                if isinstance(x, str) and x.startswith('['):
                    crew_list = ast.literal_eval(x)
                    for i in crew_list:
                        if i.get('job') == 'Director':
                            return self._clean_name(i.get('name', ''))
            except:
                pass
            return ""
        self.movies_df['director_tags'] = self.movies_df['crew'].apply(extract_director)

        # Combine everything into one massive paragraph of tags
        def combine_tags(row):
            return f"{row['overview']} {row['genres']} {row['keywords']} {row['cast_tags']} {row['director_tags']}"

        self.movies_df['tags'] = self.movies_df.apply(combine_tags, axis=1)
        self.movies_df['tags'] = self.movies_df['tags'].str.lower()
        
        self.movies_df['title_lower'] = self.movies_df['title'].str.strip().str.lower()
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title_lower']).drop_duplicates()

    def train(self):
        """Vectorizes the tags into TF-IDF numerical space."""
        print("Vectorizing text using TF-IDF...")
        
        # TF-IDF penalizes frequent words (like "the", "and") and rewards rare, descriptive words
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies_df['tags'])
        print("Model training complete.")

    def _rank_and_filter(self, sim_scores, top_n):
        """
        Takes raw similarity scores, filters bad movies, applies weighting, and returns the top_n.
        """
        # Get indices of all movies with a non-zero similarity score
        movie_indices = [i[0] for i in sim_scores if i[1] > 0]
        
        if not movie_indices:
            return pd.DataFrame()

        similar_movies = self.movies_df.iloc[movie_indices].copy()
        similar_movies['similarity_score'] = [i[1] for i in sim_scores if i[1] > 0]
        
        # Filter out low-quality/obscure movies (e.g., less than 50 votes)
        if 'vote_count' in similar_movies.columns:
            similar_movies = similar_movies[similar_movies['vote_count'] >= 50]
            
        if similar_movies.empty:
            return pd.DataFrame()

        # Apply Weighted Score: 70% Similarity + 30% Rating Quality
        max_vote = 10.0
        similar_movies['weighted_score'] = (
            (similar_movies['similarity_score'] * 0.7) +
            ((similar_movies['vote_average'] / max_vote) * 0.3)
        )
        
        # Remove duplicates
        similar_movies = similar_movies.drop_duplicates(subset=['title'])
        
        # Sort by the final weighted score
        similar_movies = similar_movies.sort_values('weighted_score', ascending=False)
        
        return similar_movies[['title', 'genres', 'vote_average', 'vote_count', 'similarity_score', 'weighted_score']].head(top_n)

    def recommend_by_movie(self, movie_title, top_n=10):
        """Mode A: Recommend based on a specific movie."""
        movie_title_lower = movie_title.lower().strip()
        if movie_title_lower not in self.indices:
            return f"Movie '{movie_title}' not found."

        idx = self.indices[movie_title_lower]
        if type(idx) == pd.Series: idx = idx.iloc[0]

        # Compute cosine similarity of this ONE movie against all others
        # We don't need a full N x N matrix, just 1 x N
        movie_vector = self.tfidf_matrix[idx]
        sim_scores_array = cosine_similarity(movie_vector, self.tfidf_matrix).flatten()
        
        # Enumerate and sort
        sim_scores = list(enumerate(sim_scores_array))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Skip the first one because it's the requested movie itself
        return self._rank_and_filter(sim_scores[1:], top_n)

    def recommend_by_preference(self, user_text, top_n=10):
        """Mode B: Recommend based on free-text preferences."""
        # Convert user's raw text into the exact same vector space
        user_vector = self.tfidf.transform([user_text.lower()])
        
        # Compute similarity of user text against all movies
        sim_scores_array = cosine_similarity(user_vector, self.tfidf_matrix).flatten()
        sim_scores = list(enumerate(sim_scores_array))
        
        return self._rank_and_filter(sim_scores, top_n)

    def recommend_hybrid(self, movie_title, extra_keywords, top_n=10):
        """Mode C: Recommend based on a movie PLUS additional keywords."""
        movie_title_lower = movie_title.lower().strip()
        if movie_title_lower not in self.indices:
            return f"Movie '{movie_title}' not found."

        idx = self.indices[movie_title_lower]
        if type(idx) == pd.Series: idx = idx.iloc[0]

        # Get the original tags of the movie and append the user's extra keywords
        original_tags = self.movies_df.iloc[idx]['tags']
        hybrid_text = f"{original_tags} {extra_keywords}"
        
        # Transform this new Frankenstein text into a vector
        hybrid_vector = self.tfidf.transform([hybrid_text.lower()])
        
        # Compute similarity
        sim_scores_array = cosine_similarity(hybrid_vector, self.tfidf_matrix).flatten()
        sim_scores = list(enumerate(sim_scores_array))
        
        # Remove the exact original movie from the results
        sim_scores = [score for score in sim_scores if score[0] != idx]
        
        return self._rank_and_filter(sim_scores, top_n)

    def get_trending_movies(self, top_n=15):
        """Returns the most popular movies for the home screen row."""
        trending = self.movies_df.sort_values('popularity', ascending=False)
        return trending[['title', 'genres', 'vote_average', 'overview', 'popularity']].head(top_n)

    def get_movies_by_genre(self, genre, top_n=15):
        """Returns the highest rated movies of a specific genre."""
        # Filter by genre and highly rated
        genre_movies = self.movies_df[self.movies_df['genres'].str.contains(genre.lower())]
        genre_movies = genre_movies[genre_movies['vote_count'] > 500]
        genre_movies = genre_movies.sort_values('vote_average', ascending=False)
        return genre_movies[['title', 'genres', 'vote_average', 'overview', 'popularity']].head(top_n)

if __name__ == "__main__":
    print("Testing Advanced Recommender...")
    rec = MovieRecommender()
    rec.load_data('tmdb_5000_movies.csv/tmdb_5000_movies.csv', 'tmdb_5000_credits.csv/tmdb_5000_credits.csv')
    rec.clean_and_prepare_data()
    rec.train()
    
    print("\n--- Mode A: Movie Based (Avatar) ---")
    print(rec.recommend_by_movie("Avatar", top_n=3)[['title', 'weighted_score']])
    
    print("\n--- Mode B: Preference Based ('Action space aliens') ---")
    print(rec.recommend_by_preference("action space aliens", top_n=3)[['title', 'weighted_score']])
    
    print("\n--- Mode C: Hybrid ('Avatar' + 'romantic drama') ---")
    print(rec.recommend_hybrid("Avatar", "romantic drama love story", top_n=3)[['title', 'weighted_score']])
