import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
raw_data = {
    "restaurant_id": [1, 2, 3, 4, 5, 6],
    "name": [
        "The Pasta Palace",
        "Taco Fiesta",
        "Sushi Zen",
        "Burger Joint",
        "Luigi's Trattoria",
        "Sakura Tokyo",
    ],
    "cuisine": ["Italian", "Mexican", "Japanese", "American", "Italian", "Japanese"],
    "price_range": ["Medium", "Low", "High", "Low", "High", "Medium"],
    "ambiance": ["Casual", "Casual", "Formal", "Casual", "Formal", "Casual"],
}
df = pd.DataFrame(raw_data)
def preprocess_data(data):
    data["cuisine"] = data["cuisine"].fillna("Unknown")
    data["price_range"] = data["price_range"].fillna("Medium")
    data["ambiance"] = data["ambiance"].fillna("Casual")
    for col in ["cuisine", "price_range", "ambiance"]:
        data[col] = data[col].astype(str).str.lower().str.strip()
    data["metadata"] = (
        data["cuisine"] + " " + data["price_range"] + " " + data["ambiance"]
    )
    return data

df_cleaned = preprocess_data(df)
class RestaurantRecommender:

    def __init__(self, dataframe):
        self.df = dataframe
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["metadata"])
    def recommend(self, user_preferences, top_n=2):
        user_soup = (
            f"{user_preferences.get('cuisine', '')} "
            f"{user_preferences.get('price_range', '')} "
            f"{user_preferences.get('ambiance', '')}"
        ).lower()

        user_vector = self.vectorizer.transform([user_soup])

        similarity_scores = cosine_similarity(user_vector, self.tfidf_matrix).flatten()

        top_indices = similarity_scores.argsort()[::-1][:top_n]

        recommendations = []
        for idx in top_indices:
            recommendations.append(
                {
                    "Restaurant": self.df.iloc[idx]["name"],
                    "Cuisine": self.df.iloc[idx]["cuisine"].capitalize(),
                    "Price": self.df.iloc[idx]["price_range"].capitalize(),
                    "Ambiance": self.df.iloc[idx]["ambiance"].capitalize(),
                    "Match Score": round(similarity_scores[idx], 4),
                }
            )
        return pd.DataFrame(recommendations)

recommender = RestaurantRecommender(df_cleaned)

user_pref_1 = {"cuisine": "Japanese", "price_range": "High", "ambiance": "Formal"}

user_pref_2 = {"cuisine": "Mexican", "price_range": "Low", "ambiance": "Casual"}

print("--- Test Case 1 Recommendations (High-End Japanese) ---")
print(recommender.recommend(user_pref_1, top_n=2).to_string(index=False))

print("\n--- Test Case 2 Recommendations (Budget Casual Mexican) ---")
print(recommender.recommend(user_pref_2, top_n=2).to_string(index=False))

