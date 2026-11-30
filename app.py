"""
Streamlit front end. Run with:  streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import claude_helper
from recommender import RecipeRecommender

load_dotenv()
DATA_PATH = "data/recipes_clean.pkl"

st.set_page_config(page_title="What Can I Cook?", page_icon="🍳", layout="wide")
st.title("🍳 What Can I Cook?")
st.write("Type the ingredients you have and I'll find recipes that use them.")


@st.cache_resource
def load_model():
    recipes = pd.read_pickle(DATA_PATH)
    return RecipeRecommender(recipes), len(recipes)


if not os.path.exists(DATA_PATH):
    st.error(f"Couldn't find {DATA_PATH}. Download the dataset and run "
             "`python prepare_data.py` first (see the README).")
    st.stop()

recommender, n_recipes = load_model()
st.caption(f"Searching {n_recipes:,} recipes from Food.com")

text = st.text_input("Ingredients (comma separated)", "chicken, garlic, rice, onion")
top_n = st.slider("How many recipes to show", 3, 20, 8)
use_claude = st.checkbox("Ask Claude for a recommendation", value=claude_helper.is_available(),
                         disabled=not claude_helper.is_available(),
                         help="Needs ANTHROPIC_API_KEY in your .env file")

if st.button("Find recipes", type="primary"):
    ingredients = [i.strip() for i in text.split(",") if i.strip()]
    results = recommender.recommend(ingredients, top_n=top_n)

    if results.empty:
        st.warning("Type at least one ingredient.")
        st.stop()

    if use_claude:
        with st.spinner("Asking Claude..."):
            try:
                st.info(claude_helper.suggest(ingredients, results))
            except Exception as e:
                st.warning(f"Claude request failed, showing plain results instead. ({e})")

    for _, row in results.iterrows():
        title = (f"{row['name']}  —  uses {row['uses']} of your {len(ingredients)} ingredients, "
                 f"needs {row['n_missing']} more")
        with st.expander(title):
            left, right = st.columns(2)
            left.markdown("**✅ You have**\n\n" + "\n".join(f"- {i}" for i in row["matched"]))
            right.markdown("**🛒 You need**\n\n" + ("\n".join(f"- {i}" for i in row["missing"])
                                                   or "Nothing! 🎉"))
            st.markdown("**Steps**")
            st.markdown("\n".join(f"{n}. {s}" for n, s in enumerate(row["instructions"], 1)))
