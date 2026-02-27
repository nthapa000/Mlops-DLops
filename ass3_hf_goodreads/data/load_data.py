import gzip, json, random, pickle
from pathlib import Path

DATA_DIR = Path("data/goodreads_data")
GENRE_FILE_MAP = {
    "children": "goodreads_reviews_children.json.gz",
    "comics_graphic": "goodreads_reviews_comics_graphic.json.gz",
    "fantasy_paranormal": "goodreads_reviews_fantasy_paranormal.json.gz",
    "history_biography": "goodreads_reviews_history_biography.json.gz",
    "mystery_thriller_crime": "goodreads_reviews_mystery_thriller_crime.json.gz",
    "poetry": "goodreads_reviews_poetry.json.gz",
    "romance": "goodreads_reviews_romance.json.gz",
    "young_adult": "goodreads_reviews_young_adult.json.gz",
}

def load_reviews_from_gz(path, head=10000, sample_size=2000):
    reviews = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= head: break
            obj = json.loads(line)
            text = obj.get("review_text", "").strip()
            if text: reviews.append(text)
    return random.sample(reviews, min(sample_size, len(reviews)))

def build_dataset():
    data = {}
    for genre, fname in GENRE_FILE_MAP.items():
        p = DATA_DIR / fname
        print(f"Loading {genre} from {p}")
        data[genre] = load_reviews_from_gz(p)
    with open("genre_reviews_dict.pickle", "wb") as f:
        pickle.dump(data, f)
    print("Saved: genre_reviews_dict.pickle")
    return data

if __name__ == "__main__":
    build_dataset()