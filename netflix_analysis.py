"""
╔══════════════════════════════════════════════════════╗
║         NETFLIX MOVIES DATA ANALYSIS                 ║
║   Python | Pandas | Matplotlib | Seaborn | ML        ║
╚══════════════════════════════════════════════════════╝

Dataset: Netflix Movies and TV Shows
Download from: https://www.kaggle.com/datasets/shivamb/netflix-shows
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#E50914', '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4',
          '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE']

# ============================================================
#  LOAD DATA
# ============================================================
def load_data():
    print("\n📂 Loading Netflix Dataset...")
    try:
        df = pd.read_csv('netflix_titles.csv')
        print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print("⚠️  Dataset not found! Generating sample data for demo...")
        return generate_sample_data()

def generate_sample_data():
    np.random.seed(42)
    n = 1000

    types       = ['Movie', 'TV Show']
    genres      = ['Drama', 'Comedy', 'Action', 'Horror', 'Romance',
                   'Documentary', 'Thriller', 'Animation', 'Crime', 'Sci-Fi']
    countries   = ['United States', 'India', 'United Kingdom', 'Canada',
                   'France', 'Japan', 'South Korea', 'Germany']
    ratings     = ['TV-MA', 'TV-14', 'TV-PG', 'PG-13', 'R', 'PG', 'G', 'TV-G']
    directors   = ['Christopher Nolan', 'Steven Spielberg', 'Martin Scorsese',
                   'Quentin Tarantino', 'James Cameron', 'David Fincher',
                   'Rian Johnson', 'Denis Villeneuve']

    df = pd.DataFrame({
        'show_id'     : [f'S{i}' for i in range(1, n+1)],
        'type'        : np.random.choice(types, n, p=[0.7, 0.3]),
        'title'       : [f'Title {i}' for i in range(1, n+1)],
        'director'    : np.random.choice(directors + [None]*3, n),
        'country'     : np.random.choice(countries, n),
        'date_added'  : pd.date_range('2015-01-01', periods=n, freq='3D').strftime('%B %d, %Y'),
        'release_year': np.random.randint(2010, 2023, n),
        'rating'      : np.random.choice(ratings, n),
        'duration'    : [f'{np.random.randint(60,180)} min' if t == 'Movie'
                         else f'{np.random.randint(1,10)} Seasons'
                         for t in np.random.choice(types, n, p=[0.7, 0.3])],
        'listed_in'   : np.random.choice(genres, n),
        'description' : [f'An exciting {g} story about adventure and discovery.'
                         for g in np.random.choice(genres, n)],
    })
    return df

# ============================================================
#  DATA CLEANING
# ============================================================
def clean_data(df):
    print("\n🧹 Cleaning Data...")
    df = df.copy()
    df.fillna({'director': 'Unknown', 'country': 'Unknown',
               'rating': 'Not Rated', 'duration': 'Unknown'}, inplace=True)
    df.drop_duplicates(inplace=True)

    # Extract year from date_added
    try:
        df['year_added'] = pd.to_datetime(df['date_added']).dt.year
    except:
        df['year_added'] = df['release_year']

    # Extract duration minutes for movies
    df['duration_int'] = df['duration'].str.extract(r'(\d+)').astype(float)

    print(f"✅ Clean dataset: {df.shape[0]} rows")
    return df

# ============================================================
#  ANALYSIS 1: Movies vs TV Shows
# ============================================================
def analysis_content_type(df):
    print("\n📊 Analysis 1: Content Type Distribution...")
    type_counts = df['type'].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    axes[0].pie(type_counts.values, labels=type_counts.index,
                autopct='%1.1f%%', colors=['#E50914', '#4ECDC4'],
                startangle=90, textprops={'fontsize': 13, 'fontweight': 'bold'})
    axes[0].set_title('Movies vs TV Shows', fontsize=14, fontweight='bold')

    # Bar chart
    bars = axes[1].bar(type_counts.index, type_counts.values,
                       color=['#E50914', '#4ECDC4'], edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, type_counts.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     str(val), ha='center', fontweight='bold', fontsize=12)
    axes[1].set_title('Count by Type', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Count')

    plt.suptitle('🎬 Netflix Content Type Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('1_content_type.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 1_content_type.png")

# ============================================================
#  ANALYSIS 2: Top Genres
# ============================================================
def analysis_genres(df):
    print("\n📊 Analysis 2: Top Genres...")
    genres = df['listed_in'].str.split(',').explode().str.strip()
    top_genres = genres.value_counts().head(10)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top_genres.index[::-1], top_genres.values[::-1],
                   color=COLORS[:len(top_genres)], edgecolor='white')
    for bar, val in zip(bars, top_genres.values[::-1]):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontweight='bold', fontsize=10)

    ax.set_title('🎭 Top 10 Genres on Netflix', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig('2_top_genres.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 2_top_genres.png")

# ============================================================
#  ANALYSIS 3: Content Added Per Year
# ============================================================
def analysis_yearly_content(df):
    print("\n📊 Analysis 3: Content Added Per Year...")
    yearly = df.groupby(['year_added', 'type']).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 5))
    yearly.plot(kind='bar', ax=ax, color=['#E50914', '#4ECDC4'],
                edgecolor='white', linewidth=1)
    ax.set_title('📅 Content Added to Netflix Per Year', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Type')
    plt.tight_layout()
    plt.savefig('3_yearly_content.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 3_yearly_content.png")

# ============================================================
#  ANALYSIS 4: Top Countries
# ============================================================
def analysis_top_countries(df):
    print("\n📊 Analysis 4: Top Countries...")
    countries = df[df['country'] != 'Unknown']['country'].str.split(',').explode().str.strip()
    top_countries = countries.value_counts().head(10)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(top_countries.index, top_countries.values,
                  color=COLORS[:len(top_countries)], edgecolor='white')
    for bar, val in zip(bars, top_countries.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(val), ha='center', fontweight='bold', fontsize=10)
    ax.set_title('🌍 Top 10 Content Producing Countries', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Country', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig('4_top_countries.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 4_top_countries.png")

# ============================================================
#  ANALYSIS 5: Ratings Distribution
# ============================================================
def analysis_ratings(df):
    print("\n📊 Analysis 5: Ratings Distribution...")
    ratings = df['rating'].value_counts().head(8)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(ratings.index, ratings.values,
                  color=COLORS[:len(ratings)], edgecolor='white')
    for bar, val in zip(bars, ratings.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(val), ha='center', fontweight='bold', fontsize=11)
    ax.set_title('⭐ Content Ratings Distribution', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Rating', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig('5_ratings.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 5_ratings.png")

# ============================================================
#  ML 1: CONTENT RECOMMENDATION SYSTEM (TF-IDF + Cosine Similarity)
# ============================================================
def ml_recommendation_system(df):
    print("\n🤖 ML 1: Content Recommendation System...")

    # Combine features for recommendation
    df['combined_features'] = (df['listed_in'].fillna('') + ' ' +
                                df['type'].fillna('') + ' ' +
                                df['rating'].fillna('') + ' ' +
                                df['description'].fillna(''))

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])

    # Cosine Similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    def get_recommendations(title_index, top_n=5):
        sim_scores = list(enumerate(cosine_sim[title_index]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        return [(df.iloc[i]['title'], df.iloc[i]['listed_in'], round(score, 3))
                for i, score in sim_scores]

    # Demo recommendations
    print("\n🎬 Sample Recommendations for Title Index 0:")
    print(f"   Base Title: {df.iloc[0]['title']} ({df.iloc[0]['listed_in']})")
    print("   Recommended:")
    for title, genre, score in get_recommendations(0):
        print(f"   → {title} | {genre} | Similarity: {score}")

    # Visualize similarity heatmap (first 10)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cosine_sim[:10, :10], annot=True, fmt='.2f',
                cmap='Reds', ax=ax, linewidths=0.5)
    ax.set_title('🔥 Content Similarity Heatmap (Top 10)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Content Index')
    ax.set_ylabel('Content Index')
    plt.tight_layout()
    plt.savefig('6_similarity_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 6_similarity_heatmap.png")
    return cosine_sim

# ============================================================
#  ML 2: PREDICT CONTENT TYPE (Movie vs TV Show)
# ============================================================
def ml_content_classifier(df):
    print("\n🤖 ML 2: Content Type Classifier (Movie vs TV Show)...")

    # Features
    le_rating  = LabelEncoder()
    le_country = LabelEncoder()
    le_genre   = LabelEncoder()

    df_ml = df.copy()
    df_ml['rating_enc']  = le_rating.fit_transform(df_ml['rating'].fillna('Unknown'))
    df_ml['country_enc'] = le_country.fit_transform(df_ml['country'].fillna('Unknown'))
    df_ml['genre_enc']   = le_genre.fit_transform(df_ml['listed_in'].fillna('Unknown'))
    df_ml['duration_int'] = df_ml['duration_int'].fillna(df_ml['duration_int'].mean())

    X = df_ml[['rating_enc', 'country_enc', 'genre_enc', 'release_year', 'duration_int']]
    y = (df_ml['type'] == 'Movie').astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    print(f"\n✅ Model Accuracy: {acc:.2f}%")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['TV Show', 'Movie']))

    # Feature Importance
    features = ['Rating', 'Country', 'Genre', 'Release Year', 'Duration']
    importance = model.feature_importances_

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(features, importance, color=COLORS[:len(features)], edgecolor='white')
    for bar, val in zip(bars, importance):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontweight='bold', fontsize=10)
    ax.set_title(f'🌲 Feature Importance - Random Forest\nAccuracy: {acc:.2f}%',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('7_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Saved: 7_feature_importance.png")
    return acc

# ============================================================
#  SUMMARY
# ============================================================
def print_summary(df, acc):
    print("\n" + "="*55)
    print("       🎬 NETFLIX ANALYSIS SUMMARY")
    print("="*55)
    print(f"  Total Titles          : {len(df)}")
    print(f"  Movies                : {len(df[df['type']=='Movie'])}")
    print(f"  TV Shows              : {len(df[df['type']=='TV Show'])}")
    print(f"  Top Genre             : {df['listed_in'].value_counts().index[0]}")
    print(f"  Top Country           : {df['country'].value_counts().index[0]}")
    print(f"  Most Common Rating    : {df['rating'].value_counts().index[0]}")
    print(f"  ML Classifier Accuracy: {acc:.2f}%")
    print("="*55)

# ============================================================
#  MAIN
# ============================================================
def main():
    print("="*55)
    print("       🎬 NETFLIX DATA ANALYSIS + ML")
    print("  Python | Pandas | Seaborn | Sklearn")
    print("="*55)

    df  = load_data()
    df  = clean_data(df)

    # EDA
    analysis_content_type(df)
    analysis_genres(df)
    analysis_yearly_content(df)
    analysis_top_countries(df)
    analysis_ratings(df)

    # ML
    ml_recommendation_system(df)
    acc = ml_content_classifier(df)

    print_summary(df, acc)
    print("\n✅ All 7 analyses + 2 ML models complete!")
    print("📁 7 charts saved as PNG files!")

if __name__ == "__main__":
    main()