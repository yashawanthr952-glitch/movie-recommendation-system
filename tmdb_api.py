import requests
import streamlit as st

API_KEY = "e598d55f29d742ccf6099a0b98877d40"
BASE_URL = "https://api.themoviedb.org/3"
IMG_BASE_URL = "https://image.tmdb.org/t/p/w500"
BACKDROP_BASE_URL = "https://image.tmdb.org/t/p/original"

@st.cache_data(ttl=86400) # Cache for 24 hours to prevent hitting API limits
def fetch_movie_images(movie_title):
    """
    Fetches the poster and backdrop URLs for a given movie title.
    Returns: (poster_url, backdrop_url)
    """
    try:
        url = f"{BASE_URL}/search/movie"
        params = {"api_key": API_KEY, "query": movie_title}
        response = requests.get(url, params=params)
        data = response.json()
        
        if data.get('results'):
            movie = data['results'][0]
            poster_path = movie.get('poster_path')
            backdrop_path = movie.get('backdrop_path')
            
            # Use sleek dark placeholders if TMDB is missing the image
            poster_url = f"{IMG_BASE_URL}{poster_path}" if poster_path else "https://via.placeholder.com/500x750/222222/E50914.png?text=Image+Not+Found"
            backdrop_url = f"{BACKDROP_BASE_URL}{backdrop_path}" if backdrop_path else "https://via.placeholder.com/1920x1080/141414/141414.png"
            
            return poster_url, backdrop_url
    except Exception as e:
        print(f"TMDB Error: {e}")
        
    return "https://via.placeholder.com/500x750/222222/E50914.png?text=Error", "https://via.placeholder.com/1920x1080/141414/141414.png"
