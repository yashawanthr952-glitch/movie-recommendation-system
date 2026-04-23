import pandas as pd 

movies=pd.read_csv(r"C:\\Users\\MUKKU\\OneDrive\\Desktop\\yashawnth\\projects\\movie recomendation systerm\\tmdb_5000_movies.csv\\tmdb_5000_movies.csv")
credits=pd.read_csv(r"C:\\Users\\MUKKU\\OneDrive\\Desktop\\yashawnth\\projects\\movie recomendation systerm\\tmdb_5000_credits.csv\\tmdb_5000_credits.csv")

movies = movies.merge(credits, left_on="id", right_on="movie_id")

print(movies.head())
