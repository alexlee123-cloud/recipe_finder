"""
Step 1: turn the raw Food.com recipes.csv into a small, clean file the app can load fast.

Usage:
    python prepare_data.py                      # reads data/recipes.csv
    python prepare_data.py path/to/recipes.csv  # or point it at the file
"""
import html
import os
import re
import sys

import pandas as pd

RAW_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/recipes.csv"
OUT_PATH = "data/recipes_clean.pkl"
MAX_RECIPES = 50_000
MIN_INGREDIENTS = 3


def parse_r_list(value):
    """The Food.com CSV stores lists the way R prints them: c("a", "b", "c").
    Turn that string into a normal Python list of strings."""
    if not isinstance(value, str) or value in ("character(0)", "NA"):
        return []
    items = re.findall(r'"((?:[^"\\]|\\.)*)"', value)
    if not items:  # a single value is sometimes stored without c("...")
        items = [value]
    return [html.unescape(item).strip() for item in items if item.strip()]


def clean_ingredient(text):
    """Lowercase, drop anything in parentheses and extra punctuation."""
    text = text.lower()
    text = re.sub(r"\(.*?\)", " ", text)
    text = re.sub(r"[^a-z\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    print(f"Reading {RAW_PATH} ...")
    columns = ["RecipeId", "Name", "RecipeIngredientParts", "RecipeInstructions",
               "AggregatedRating", "TotalTime", "RecipeCategory"]
    df = pd.read_csv(RAW_PATH, usecols=lambda c: c in columns)
    print(f"Loaded {len(df):,} recipes")

    df["ingredients"] = df["RecipeIngredientParts"].apply(parse_r_list)
    df["ingredients"] = df["ingredients"].apply(
        lambda items: sorted({clean_ingredient(i) for i in items} - {""}))
    df["instructions"] = df["RecipeInstructions"].apply(parse_r_list)

    df = df[df["ingredients"].str.len() >= MIN_INGREDIENTS]
    df = df[df["instructions"].str.len() > 0]
    df = df.dropna(subset=["Name"]).drop_duplicates(subset=["Name"])

    # Prefer recipes people actually rated, then keep the first MAX_RECIPES
    df = df.sort_values("AggregatedRating", ascending=False, na_position="last")
    df = df.head(MAX_RECIPES).reset_index(drop=True)

    out = pd.DataFrame({
        "name": df["Name"].apply(html.unescape).str.strip(),
        "ingredients": df["ingredients"],
        "instructions": df["instructions"],
        "rating": df.get("AggregatedRating"),
        "category": df.get("RecipeCategory"),
    })
    os.makedirs("data", exist_ok=True)
    out.to_pickle(OUT_PATH)
    print(f"Saved {len(out):,} recipes to {OUT_PATH}")


if __name__ == "__main__":
    main()
