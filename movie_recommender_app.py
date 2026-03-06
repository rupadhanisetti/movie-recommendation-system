   #   streamlit run movie_recommender_app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import requests
import os
import csv

# ------------------ CONFIGURATION ------------------
st.set_page_config(page_title="🎬 Movie Recommender", layout="centered")
TMDB_API_KEY = ""  # Add your TMDB API key here (optional)

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    movies = pd.read_csv("movies.csv")
    ratings = pd.read_csv("ratings.csv")
    movies['genres'] = movies['genres'].fillna('')
    return movies, ratings

movies, ratings = load_data()

# File to store user ratings
RATINGS_FILE = os.path.join(os.getcwd(), "users_ratings.csv")

if os.path.exists(RATINGS_FILE):
    user_df = pd.read_csv(RATINGS_FILE)
    user_ratings = dict(zip(user_df['movieId'], user_df['rating']))
else:
    user_ratings = {}

# ------------------ FUNCTIONS ------------------
def save_user_ratings():
    if user_ratings:
        with open(RATINGS_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["movieId", "rating"])
            for mid, rate in user_ratings.items():
                writer.writerow([mid, rate])

def get_top_trending_movies(movies, ratings, top_n=5):
    avg_ratings = ratings.groupby('movieId')['rating'].mean()
    top_ids = avg_ratings.sort_values(ascending=False).head(top_n).index
    return movies[movies['movieId'].isin(top_ids)][['title', 'genres']]

def get_movie_poster(title):
    if not TMDB_API_KEY:
        return None
    url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={title}"
    response = requests.get(url).json()
    if response['results']:
        poster_path = response['results'][0]['poster_path']
        return f"https://image.tmdb.org/t/p/w200{poster_path}"
    return None

# Content-based filtering using genres
def build_similarity_matrix(movies):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    return cosine_similarity(tfidf_matrix, tfidf_matrix)

similarity_matrix = build_similarity_matrix(movies)

def hybrid_recommendation(user_ratings, movies, ratings, similarity_matrix, top_n=5):
    if not user_ratings:
        return get_top_trending_movies(movies, ratings, top_n)

    # Collaborative filtering part
    user_item_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')
    temp_user = pd.Series(user_ratings, name='you')
    user_item_matrix = pd.concat([user_item_matrix, temp_user.to_frame().T])
    filled_matrix = user_item_matrix.fillna(0)
    sim = cosine_similarity(filled_matrix)
    sim_df = pd.DataFrame(sim, index=filled_matrix.index, columns=filled_matrix.index)
    sim_scores = sim_df['you'].drop('you')
    top_user = sim_scores.idxmax() if not sim_scores.empty else None

    # Content-based filtering part
    liked_movies = [mid for mid, rate in user_ratings.items() if rate >= 4]
    sim_scores_content = pd.Series([0]*len(movies))
    for movie_id in liked_movies:
        idx = movies[movies['movieId'] == movie_id].index[0]
        sim_scores_content += similarity_matrix[idx]
    sim_scores_content.index = movies.index

    # Combine collaborative + content-based
    collaborative_recs = pd.Series()
    if top_user:
        top_user_ratings = user_item_matrix.loc[top_user]
        collaborative_recs = top_user_ratings.drop(index=user_ratings.keys()).sort_values(ascending=False)

    combined = sim_scores_content
    if not collaborative_recs.empty:
        for mid, val in collaborative_recs.items():
            movie_idx = movies[movies['movieId'] == mid].index[0]
            combined[movie_idx] += val

    combined = combined.drop(movies[movies['movieId'].isin(user_ratings.keys())].index, errors='ignore')
    top_indices = combined.sort_values(ascending=False).head(top_n).index
    return movies.iloc[top_indices][['title', 'genres']]

# ------------------ UI ------------------
st.title("🎬 Movie Recommendation System")
st.write("Search, rate movies, and get **personalized recommendations**!")

# Search and rate movies
st.subheader("🔍 Search for a movie to rate")
search = st.text_input("Enter movie title:")
if search:
    search_results = movies[movies['title'].str.contains(search, case=False, na=False)]
    if not search_results.empty:
        for _, row in search_results.iterrows():
            movie_id = row['movieId']
            default = int(user_ratings.get(movie_id, 0))
            rating = st.slider(f"{row['title']} ({row['genres']})", 0, 5, default, 1, key=f"rate_{movie_id}")
            if rating > 0:
                user_ratings[movie_id] = rating
    else:
        st.info("No movies found with that title.")

# Save ratings
if st.button("💾 Save My Ratings"):
    save_user_ratings()
    st.success("Your ratings have been saved!")

# Display user ratings
if user_ratings:
    st.subheader("✅ Your Ratings")
    user_df = pd.DataFrame(list(user_ratings.items()), columns=["movieId", "rating"])
    st.table(user_df.merge(movies, on='movieId')[["title", "rating"]])

# Recommendations
st.subheader("🎯 Recommended Movies for You")
recommended_movies = hybrid_recommendation(user_ratings, movies, ratings, similarity_matrix)
for _, row in recommended_movies.iterrows():
    poster = get_movie_poster(row['title'])
    if poster:
        st.image(poster, width=100)
    st.write(f"**{row['title']}** ({row['genres']})")

# Trending movies
st.subheader("🔥 Top Trending Movies")
trending = get_top_trending_movies(movies, ratings)
st.table(trending)
