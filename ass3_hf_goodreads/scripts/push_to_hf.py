from huggingface_hub import login
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

HF_REPO = "nthapa/distilbert-goodreads-genres"

login()

model = DistilBertForSequenceClassification.from_pretrained("distilbert-goodreads-genres")
tok = DistilBertTokenizerFast.from_pretrained("distilbert-goodreads-genres")

model.push_to_hub(HF_REPO)
tok.push_to_hub(HF_REPO)