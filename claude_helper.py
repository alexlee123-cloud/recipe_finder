"""
Optional: ask Claude to look at the top matches and suggest which one to cook.
Only runs if ANTHROPIC_API_KEY is set (in .env or your environment).
"""
import os

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")


def is_available():
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def suggest(user_ingredients, results, how_many=5):
    import anthropic  # imported here so the app still runs without the package

    lines = []
    for i, row in results.head(how_many).iterrows():
        lines.append(
            f"{i + 1}. {row['name']} (similarity {row['similarity']:.2f})\n"
            f"   has: {', '.join(row['matched']) or 'none'}\n"
            f"   missing: {', '.join(row['missing']) or 'nothing'}"
        )
    prompt = (
        f"I have these ingredients: {', '.join(user_ingredients)}.\n\n"
        f"A TF-IDF search found these recipes:\n\n" + "\n".join(lines) + "\n\n"
        "Rank these recipes from best to worst for me to cook right now, mostly based on "
        "how few ingredients I'd need to buy. Then, in two or three sentences, tell me which "
        "one to make and any easy substitutions for missing ingredients. Keep it short."
    )

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},
        # If the main model declines, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "Claude declined to answer this one."
    return "".join(block.text for block in response.content if block.type == "text")
