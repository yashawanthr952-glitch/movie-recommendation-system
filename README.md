# 🍿 Netflix-Clone AI Recommendation System

A production-ready, multi-modal Movie Recommendation System featuring a custom Netflix-style UI. Built with Python, Pandas, Scikit-Learn, and Streamlit.

## ✨ Features

- **🎬 Netflix-Style UI:** Custom CSS injected into Streamlit to create a dark-themed, horizontal-scrolling interface with hover animations and a dynamic Hero Banner.
- **🧠 Multi-Modal AI Engine:**
  - **Mode A (Movie Match):** Enter a movie and get similar titles using item-item cosine similarity.
  - **Mode B (Vibe Match):** Free-text NLP search. Type "Action movies in space with aliens" and the TF-IDF vectorizer will find the closest matches.
  - **Mode C (Hybrid):** Combine a base movie with extra keywords to tweak the recommendations.
- **📡 Live TMDB API Integration:** Automatically fetches high-quality movie posters and backdrops in real-time.
- **⚖️ Smart Ranking Formula:** Prevents obscure, low-quality movies from being recommended by using a custom weighted score: `(0.7 * Similarity) + (0.3 * TMDB Rating)`.

## 🛠️ Tech Stack

- **Data Processing:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-Learn (TF-IDF Vectorizer, Cosine Similarity)
- **Frontend / UI:** Streamlit (with injected HTML/CSS)
- **External APIs:** TMDB API (The Movie Database)

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/netflix-ai-recommender.git
cd netflix-ai-recommender
```

### 2. Install dependencies
```bash
pip install pandas numpy scikit-learn streamlit requests
```

### 3. Add Datasets
Due to file size limits, the CSV datasets are not included.
1. Download the **TMDB 5000 Movies Dataset** from Kaggle.
2. Place the files in the root directory like this:
   - `tmdb_5000_movies.csv/tmdb_5000_movies.csv`
   - `tmdb_5000_credits.csv/tmdb_5000_credits.csv`

### 4. Run the app
```bash
python -m streamlit run app.py
```
*The app will automatically open in your web browser at `http://localhost:8501`.*

## 📂 Project Structure

- `app.py`: The main Streamlit frontend containing custom CSS and layout logic.
- `movie_recommender.py`: The core Machine Learning class that handles data cleaning, feature engineering, and the TF-IDF matrix.
- `tmdb_api.py`: Helper functions to fetch posters and backdrop images from the TMDB API.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
