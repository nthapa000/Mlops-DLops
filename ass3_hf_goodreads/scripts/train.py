import os, random, torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score
from data.load_data import build_dataset
from models.config import MODEL_NAME, MAX_LENGTH, OUTPUT_DIR

os.environ["WANDB_DISABLED"] = "true"

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, enc, lab): self.enc, self.lab = enc, lab
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.lab[i])
        return item
    def __len__(self): return len(self.lab)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds)}

def main():
    data = build_dataset()
    train_texts, train_labels, test_texts, test_labels = [], [], [], []
    for genre, reviews in data.items():
        reviews = random.sample(reviews, 1000)
        train_texts += reviews[:800]; train_labels += [genre]*800
        test_texts += reviews[800:];  test_labels += [genre]*200

    label2id = {l:i for i,l in enumerate(set(train_labels))}
    id2label = {i:l for l,i in label2id.items()}

    tok = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    tr_enc = tok(train_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
    te_enc = tok(test_texts,  truncation=True, padding=True, max_length=MAX_LENGTH)

    tr_lab = [label2id[l] for l in train_labels]
    te_lab = [label2id[l] for l in test_labels]

    tr_ds, te_ds = MyDataset(tr_enc, tr_lab), MyDataset(te_enc, te_lab)

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )

    args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=10,
        per_device_eval_batch_size=16,
        evaluation_strategy="epoch",
        logging_steps=100,
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to=[]
    )

    trainer = Trainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=te_ds, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tok.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()