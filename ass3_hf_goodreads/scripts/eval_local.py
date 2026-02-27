from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast, Trainer
from sklearn.metrics import classification_report
import pickle, random, torch

MODEL_PATH = "distilbert-goodreads-genres"

def main():
    data = pickle.load(open("genre_reviews_dict.pickle", "rb"))
    texts, labels = [], []
    for g, rs in data.items():
        rs = random.sample(rs, 200)
        texts += rs; labels += [g]*len(rs)

    tok = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
    enc = tok(texts, truncation=True, padding=True)

    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    label2id = model.config.label2id
    lab_enc = [label2id[l] for l in labels]

    class DS(torch.utils.data.Dataset):
        def __init__(self, e, l): self.e, self.l = e, l
        def __getitem__(self, i):
            it = {k: torch.tensor(v[i]) for k, v in self.e.items()}
            it["labels"] = torch.tensor(self.l[i]); return it
        def __len__(self): return len(self.l)

    ds = DS(enc, lab_enc)
    preds = Trainer(model=model).predict(ds).predictions.argmax(-1)
    id2label = model.config.id2label
    preds = [id2label[p] for p in preds]
    print(classification_report(labels, preds))

if __name__ == "__main__":
    main()