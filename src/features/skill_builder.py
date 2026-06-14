import re
from collections import Counter

STOPWORDS = set([
    "experience", "work", "year", "years", "team",
    "responsible", "including", "using", "skill"
])

def generate_skill_db(df):
    phrases = []

    for text in df["resume_text"]:
        text = text.lower()

        words = re.findall(r'\b[a-zA-Z]{3,}\b', text)

        # remove junk words
        words = [w for w in words if w not in STOPWORDS]

        # bigrams
        bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]

        phrases.extend(words)
        phrases.extend(bigrams)

    common = Counter(phrases).most_common(400)

    return [w for w, _ in common]