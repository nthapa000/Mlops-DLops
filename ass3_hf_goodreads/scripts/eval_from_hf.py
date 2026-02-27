import gzip, json, torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer
from sklearn.metrics import classification_report

HF_REPO = "nthapa/distilbert-goodreads-genres"

GENRE_FILES = {
    "children": "data/goodreads_data/goodreads_reviews_children.json.gz",
    "comics_graphic": "data/goodreads_data/goodreads_reviews_comics_graphic.json.gz",
    "fantasy_paranormal": "data/goodreads_data/goodreads_reviews_fantasy_paranormal.json.gz",
    "history_biography": "data/goodreads_data/goodreads_reviews_history_biography.json.gz",
    "mystery_thriller_crime": "data/goodreads_data/goodreads_reviews_mystery_thriller_crime.json.gz",
    "poetry": "data/goodreads_data/goodreads_reviews_poetry.json.gz",
    "romance": "data/goodreads_data/goodreads_reviews_romance.json.gz",
    "young_adult": "data/goodreads_data/goodreads_reviews_young_adult.json.gz",
}

def load_reviews(path, n=50):
    texts = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            texts.append(json.loads(line)["review_text"])
    return texts

class EvalDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

def main():
    texts, labels = [], []
    label2id = {g: i for i, g in enumerate(GENRE_FILES.keys())}
    id2label = {v: k for k, v in label2id.items()}

    for genre, path in GENRE_FILES.items():
        rs = load_reviews(path, n=50)
        texts.extend(rs)
        labels.extend([label2id[genre]] * len(rs))

    tokenizer = DistilBertTokenizerFast.from_pretrained(HF_REPO)
    model = DistilBertForSequenceClassification.from_pretrained(HF_REPO)
    model.eval()

    enc = tokenizer(texts, truncation=True, padding=True, max_length=256)
    ds = EvalDataset(enc, labels)

    trainer = Trainer(model=model)
    preds = trainer.predict(ds).predictions.argmax(-1)

    pred_labels = [id2label[i] for i in preds]
    true_labels = [id2label[i] for i in labels]

    print(classification_report(true_labels, pred_labels))

if __name__ == "__main__":
    main()