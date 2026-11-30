# What Can I Cook?

Type in the ingredients you have, and the app finds recipes that use them. It shows which ingredients you already have, which ones you'd need to buy, and the steps to make it.

Final project for Machine Learning and Robotics.

![Screenshot of the app searching for chicken, garlic, rice and onion](screenshot.png)

## How it works

1. **Data.** About 50,000 recipes from the Food.com "Recipes and Reviews" dataset on Kaggle. `prepare_data.py` cleans the ingredient lists (the CSV stores them as R-style strings like `c("garlic", "onion")`) and saves a smaller file.
2. **Matching.** Each recipe's ingredient list is turned into a TF-IDF vector with scikit-learn, so rare ingredients count for more than common ones like salt. Your ingredients become a vector the same way, and cosine similarity picks the 200 closest recipes.
3. **Have vs. need, and re-ranking.** For each candidate, the app splits the recipe's ingredients into ones you have and ones you're missing, then re-ranks the candidates: recipes that use more of your ingredients come first, and among those, the ones that need the fewest extra ingredients. Cosine similarity alone tends to favor very short recipes, like a three-ingredient sauce, so this step makes the results more useful for actually cooking.
4. **Optional Claude suggestion.** If you add an Anthropic API key, the top 5 matches are sent to Claude, which ranks them by how few ingredients you'd need to buy and suggests substitutions. Without a key the app works the same, just without this box.
5. **Bonus: cuisine classifier.** `cuisine_classifier.py` trains a logistic regression on the Kaggle "What's Cooking?" data to predict a recipe's cuisine (Italian, Mexican, etc.) from its ingredients.

## Setup

You need Python 3.10 or newer.

```bash
git clone <this repo>
cd recipe-finder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Get the data

1. Go to https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews (free Kaggle account needed) and click **Download**.
2. Unzip it and put `recipes.csv` in a folder called `data/` inside this project, so the path is `data/recipes.csv`. You don't need `reviews.csv` or the parquet files.
3. Run:

```bash
python prepare_data.py
```

This takes a minute or two and creates `data/recipes_clean.pkl`.

### (Optional) Claude suggestions

```bash
cp .env.example .env
```

Then open `.env` and paste your key from https://console.anthropic.com after `ANTHROPIC_API_KEY=`.

## Run it

```bash
streamlit run app.py
```

It opens in your browser at http://localhost:8501.

## Bonus: cuisine classifier

Download `train.json` from https://www.kaggle.com/competitions/whats-cooking/data (you have to accept the competition rules), put it in `data/`, and run:

```bash
python cuisine_classifier.py
```

It prints the test accuracy and a per-cuisine report.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit web interface |
| `recommender.py` | TF-IDF model and cosine similarity search |
| `prepare_data.py` | Cleans the raw Food.com CSV |
| `claude_helper.py` | Optional Claude ranking and suggestion |
| `cuisine_classifier.py` | Bonus cuisine prediction experiment |

## Data and references

- Food.com Recipes and Reviews, Kaggle (irkaal/foodcom-recipes-and-reviews)
- What's Cooking?, Kaggle competition (Yummly data)
- Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011
