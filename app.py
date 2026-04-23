import streamlit as st
import pandas as pd
from movie_recommender import MovieRecommender
from tmdb_api import fetch_movie_images

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Netlfix Clone Recommender", layout="wide", page_icon="🍿")

# --- CUSTOM NETFLIX CSS ---
def inject_custom_css():
    st.markdown("""
    <style>
    /* Dark Theme Basics */
    .stApp {
        background-color: #141414;
        color: white;
    }
    
    /* Hide default Streamlit styling */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Typography */
    h1, h2, h3 {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: bold;
    }
    
    /* Custom Red Highlights */
    .netflix-red {
        color: #E50914 !important;
    }
    
    /* Horizontal Scroll Magic for Streamlit Columns */
    [data-testid="column"] {
        min-width: 180px !important;
        max-width: 180px !important;
        transition: transform 0.3s ease;
        padding: 5px;
    }
    [data-testid="column"]:hover {
        transform: scale(1.05);
        z-index: 10;
    }
    [data-testid="stHorizontalBlock"] {
        overflow-x: auto;
        flex-wrap: nowrap;
        padding-bottom: 20px;
        scroll-behavior: smooth;
    }
    [data-testid="stHorizontalBlock"]::-webkit-scrollbar {
        height: 8px;
    }
    [data-testid="stHorizontalBlock"]::-webkit-scrollbar-thumb {
        background: #333;
        border-radius: 4px;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: transparent;
        color: white;
        border: 1px solid white;
        border-radius: 4px;
        width: 100%;
        margin-top: 5px;
    }
    .stButton>button:hover {
        background-color: #E50914;
        border-color: #E50914;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    rec = MovieRecommender()
    rec.load_data('tmdb_5000_movies.csv/tmdb_5000_movies.csv', 'tmdb_5000_credits.csv/tmdb_5000_credits.csv')
    rec.clean_and_prepare_data()
    rec.train()
    return rec

inject_custom_css()

with st.spinner("Initializing AI Engine..."):
    model = load_model()

# --- SESSION STATE ---
# Track the currently selected movie to display in the Hero section or Details view
if 'selected_movie' not in st.session_state:
    st.session_state.selected_movie = "Interstellar"
if 'search_query' not in st.session_state:
    st.session_state.search_query = ""

# --- COMPONENT: HERO SECTION ---
def render_hero(movie_title):
    poster, backdrop = fetch_movie_images(movie_title)
    
    # Fallback to poster if backdrop is None
    bg_image = backdrop if backdrop else poster
    
    # We use st.container and markdown to create a hero banner
    # Streamlit doesn't support background images on containers directly, so we inject CSS for it
    hero_css = f"""
    <style>
    .hero-container {{
        background-image: linear-gradient(to right, rgba(20,20,20,1) 15%, rgba(20,20,20,0.5) 50%, rgba(20,20,20,0) 100%), url('{bg_image}');
        background-size: cover;
        background-position: center top;
        height: 65vh;
        border-radius: 10px;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        padding: 50px;
        margin-bottom: 30px;
    }}
    .hero-title {{
        font-size: 4rem;
        font-weight: 900;
        margin-bottom: 10px;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.8);
    }}
    .hero-buttons {{
        display: flex;
        gap: 15px;
        margin-top: 20px;
    }}
    .btn-play {{
        background-color: white;
        color: black;
        padding: 10px 30px;
        font-size: 1.2rem;
        font-weight: bold;
        border-radius: 4px;
        text-decoration: none;
    }}
    .btn-list {{
        background-color: rgba(109, 109, 110, 0.7);
        color: white;
        padding: 10px 30px;
        font-size: 1.2rem;
        font-weight: bold;
        border-radius: 4px;
        text-decoration: none;
    }}
    </style>
    <div class="hero-container">
        <h1 class="hero-title">{movie_title}</h1>
        <div class="hero-buttons">
            <a href="#" class="btn-play">▶ Play</a>
            <a href="#" class="btn-list">+ My List</a>
        </div>
    </div>
    """
    st.markdown(hero_css, unsafe_allow_html=True)

# --- COMPONENT: MOVIE ROW ---
def render_movie_row(title, dataframe):
    if dataframe is None or dataframe.empty or isinstance(dataframe, str):
        return
        
    st.markdown(f"### {title}")
    
    # Create columns. Because of our custom CSS, these will scroll horizontally!
    cols = st.columns(len(dataframe))
    
    for i, row in enumerate(dataframe.itertuples()):
        with cols[i]:
            poster, _ = fetch_movie_images(row.title)
            st.image(poster, use_container_width=True)
            
            # Use a button to trigger updating the Hero section
            if st.button("Details", key=f"btn_{title}_{row.title}_{i}"):
                st.session_state.selected_movie = row.title
                st.rerun()

# --- TOP NAVIGATION / SEARCH ---
st.markdown("<h1 class='netflix-red' style='font-size: 2rem; margin-top:-40px;'>N E T F L I X  <span style='color:white; font-size: 1rem;'>AI Clone</span></h1>", unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    search_input = st.text_input("🔍 Search movies, genres, or describe your vibe...", placeholder="e.g., Action space aliens")
with col2:
    st.write("") # Spacer
    if st.button("Search"):
        st.session_state.search_query = search_input

# --- MAIN LAYOUT ---
if search_input:
    # If user is searching, we replace the home screen with search results
    st.markdown(f"## Search Results for '{search_input}'")
    
    # Try movie mode first, if it fails, try preference mode
    results = model.recommend_by_movie(search_input, top_n=10)
    if isinstance(results, str): # Movie not found exactly, use AI preference text search
        results = model.recommend_by_preference(search_input, top_n=15)
        
    # We display results in a grid-like fashion by rendering multiple rows
    if not isinstance(results, str) and not results.empty:
        # Split into chunks of 5 for a grid
        chunks = [results.iloc[i:i + 5] for i in range(0, len(results), 5)]
        for idx, chunk in enumerate(chunks):
            render_movie_row(f"Row {idx+1}", chunk)
    else:
        st.warning("No movies matched your vibe. Try different keywords.")

else:
    # --- HOME SCREEN ---
    
    # 1. Hero Section (Shows details of the clicked movie, or Interstellar by default)
    render_hero(st.session_state.selected_movie)
    
    # Fetch details for the selected movie to show overview and recommendations
    # If the exact title isn't in the dataset (maybe API returned something slightly different), we handle it
    
    # 2. Recommendations Row ("Because you selected...")
    sim_movies = model.recommend_by_movie(st.session_state.selected_movie, top_n=10)
    if not isinstance(sim_movies, str):
        render_movie_row(f"Because you selected {st.session_state.selected_movie}", sim_movies)
        
    # 3. Trending Row
    trending = model.get_trending_movies(top_n=12)
    render_movie_row("Trending Now", trending)
    
    # 4. Action Blockbusters
    action = model.get_movies_by_genre("action", top_n=12)
    render_movie_row("Action Blockbusters", action)
    
    # 5. Sci-Fi Picks
    scifi = model.get_movies_by_genre("science fiction", top_n=12)
    render_movie_row("Sci-Fi Masterpieces", scifi)
