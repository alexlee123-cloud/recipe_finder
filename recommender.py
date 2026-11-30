"""
The machine learning part: find recipes whose ingredients are most similar
to what the user has, using TF-IDF vectors and cosine similarity.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class RecipeRecommender:
    def __init__(self, recipes: pd.DataFrame):
        self.recipes = recipes
        # Each recipe becomes one "document": its ingredients joined by spaces.
        documents = recipes["ingredients"].apply(" ".join)
        # TF-IDF gives rare ingredients (saffron) more weight than common ones (salt).
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
        self.matrix = self.vectorizer.fit_transform(documents)

    def recommend(self, user_ingredients, top_n=10, candidates=200):
        """Return the top_n recipes that best fit the user's ingredient list.

        Step 1: TF-IDF + cosine similarity picks the `candidates` closest recipes.
        Step 2: re-rank those by how many of the user's ingredients each recipe
        uses, then by how few extra ingredients it needs. Cosine alone favors very
        short recipes (a 3-ingredient sauce that shares one rare word), so this
        second step makes the results more useful for actually cooking.
        """
        user_ingredients = [i.strip().lower() for i in user_ingredients if i.strip()]
        if not user_ingredients:
            return pd.DataFrame()

        query = self.vectorizer.transform([" ".join(user_ingredients)])
        # Vectors are L2-normalized, so the dot product IS the cosine similarity.
        scores = linear_kernel(query, self.matrix).ravel()
        best = scores.argsort()[::-1][:candidates]

        results = self.recipes.iloc[best].copy()
        results["similarity"] = scores[best]
        matched, missing = zip(*(split_ingredients(r, user_ingredients)
                                 for r in results["ingredients"]))
        results["matched"] = matched
        results["missing"] = missing
        results["uses"] = [count_used(m, user_ingredients) for m in matched]
        results["n_missing"] = [len(m) for m in missing]

        results = results.sort_values(["uses", "n_missing", "similarity"],
                                      ascending=[False, True, False])
        return results.head(top_n).reset_index(drop=True)


def count_used(matched, user_ingredients):
    """How many of the user's ingredients show up in the recipe's matched list."""
    return sum(any(ingredient_matches(m, u) for m in matched) for u in user_ingredients)


def ingredient_matches(recipe_ingredient, user_ingredient):
    """True if every word the user typed starts a word in the recipe ingredient,
    so 'chicken' matches 'boneless chicken breast' and 'egg' matches 'eggs',
    but 'salt' does not match 'unsalted butter'."""
    words = recipe_ingredient.split()
    return all(any(w.startswith(u) for w in words) for u in user_ingredient.split())


def split_ingredients(recipe_ingredients, user_ingredients):
    """Split a recipe's ingredients into ones the user has and ones they don't."""
    matched, missing = [], []
    for ingredient in recipe_ingredients:
        if any(ingredient_matches(ingredient, u) for u in user_ingredients):
            matched.append(ingredient)
        else:
            missing.append(ingredient)
    return matched, missing
