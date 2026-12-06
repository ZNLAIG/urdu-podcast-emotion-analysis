"""Text encoders and portable, array-only emotion inference."""

from pathlib import Path
import unicodedata

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer


ENCODERS = {
    "xlmr": "FacebookAI/xlm-roberta-base",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
MAX_LENGTH = 128
BATCH_SIZE = 16
HASH_DIM = 2048


def clean_text(text):
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


class TextEncoder:
    def __init__(self, name, device="cpu"):
        self.name = name
        self.device = device
        if name in ("char_hash", "word_hash"):
            options = (
                {"analyzer": "char", "ngram_range": (2, 5)}
                if name == "char_hash"
                else {"tokenizer": str.split, "token_pattern": None, "ngram_range": (1, 2)}
            )
            self.vectorizer = HashingVectorizer(
                n_features=HASH_DIM, alternate_sign=False, lowercase=False,
                norm="l2", dtype=np.float32, **options,
            )
        else:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.torch = torch
            if device == "cpu":
                torch.set_num_threads(min(torch.get_num_threads(), 4))
            self.tokenizer = AutoTokenizer.from_pretrained(ENCODERS[name])
            dtype = torch.float16 if device == "cuda" else torch.float32
            self.model = AutoModel.from_pretrained(ENCODERS[name], torch_dtype=dtype)
            self.model.to(device).eval()

    def encode_batch(self, texts):
        texts = [clean_text(text) for text in texts]
        if self.name in ("char_hash", "word_hash"):
            return self.vectorizer.transform(texts).toarray()
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            states = self.model(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()

    def encode(self, texts, on_batch=None):
        batches = []
        for start in range(0, len(texts), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(texts))
            batches.append(self.encode_batch(texts[start:end]))
            if on_batch is not None:
                on_batch(end, len(texts))
        return np.concatenate(batches)


class EmotionPredictor:
    def __init__(self, model_path):
        with np.load(Path(model_path), allow_pickle=False) as artifact:
            self.labels = artifact["labels"]
            self.weights = [artifact[f"w{i}"] for i in range(int(artifact["layers"]))]
            self.biases = [artifact[f"b{i}"] for i in range(len(self.weights))]
            self.encoder = TextEncoder(str(artifact["encoder"]))

    def predict(self, texts, on_batch=None):
        vector = self.encoder.encode(texts, on_batch)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            vector = np.maximum(vector @ weight + bias, 0)
        scores = softmax(vector @ self.weights[-1] + self.biases[-1], axis=1)
        indexes = scores.argmax(axis=1)
        return self.labels[indexes], scores[np.arange(len(indexes)), indexes]
