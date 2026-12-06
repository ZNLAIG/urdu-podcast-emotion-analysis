"""Run in Colab with %run /content/Phase_Two_Colab.py or use Python locally."""

# %% Urdu Podcast Emotion Analysis

from pathlib import Path
import os
import subprocess
import sys

try:
    from google.colab import files as colab_files
except ImportError:
    colab_files = None

IN_COLAB = colab_files is not None
RUN_MODE = os.getenv("PHASE2_MODE", "course")
default_data = Path("/content/files") if IN_COLAB else Path("files")
DATA_DIR = Path(os.getenv("PHASE2_DATA", str(default_data)))
RESULTS_DIR = Path(os.getenv("PHASE2_RESULTS", "results_course" if RUN_MODE == "course" else "results_local"))
APP_DIR = Path(os.getenv("PHASE2_APP", "app_course" if RUN_MODE == "course" else "app_local"))
os.environ.setdefault("MPLBACKEND", "Agg")

if IN_COLAB and not any(DATA_DIR.glob("*.csv")):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Select your four authorized episode CSVs.")
    for name, content in colab_files.upload().items():
        filename = Path(name).name
        if Path(filename).suffix.lower() == ".csv":
            (DATA_DIR / Path(filename).with_suffix(".csv").name).write_bytes(content)

episode_files = sorted(DATA_DIR.glob("*.csv"))
if not episode_files:
    raise FileNotFoundError(f"Place your authorized episode CSVs in {DATA_DIR.resolve()}.")

if RUN_MODE == "course":
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--index-url",
            "https://download.pytorch.org/whl/cpu", "torch>=2.6,<3",
        ])
        import torch
    runtime = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU, float32"
    print("Training runtime:", runtime, flush=True)

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "transformers>=4.49,<5", "sentencepiece>=0.2,<1",
                           "scikit-learn>=1.5,<2", "numpy>=1.26,<3", "pandas>=2.2,<3",
                           "scipy>=1.12,<2", "matplotlib>=3.8,<4", "threadpoolctl>=3,<4"])

print(f"Found {len(episode_files)} episode CSVs in {DATA_DIR.resolve()}.")

# %% Encoders and portable predictor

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


# %% Setup and dataset audit

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
import json
import re
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits



SEEDS = (17, 41, 73)
WEAK = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")
HUMAN = tuple(sorted((*WEAK, "contempt", "excited", "hopeful", "sarcastic", "sympathetic")))
EMOTION_ALIASES = {
    "angry": "anger", "happiness": "happy", "joy": "happy", "sadness": "sad",
    "excitement": "excited", "hope": "hopeful", "sympathy": "sympathetic",
    "sarcasm": "sarcastic", "fearful": "fear", "surprised": "surprise",
}
GENRE_ALIASES = {
    "news/political podcast": "politics", "political": "politics",
    "social and cultural issues": "social cultural issues",
    "social & cultural issues": "social cultural issues",
    "travel": "traveling", "travelling": "traveling", "tech": "information technology",
}
REQUIRED = {"episode", "segment_id", "start_s", "llm_label", "human_label", "genre", "reviewed"}
STEPS = 80
HIDDEN = 32


def labels_for(frame, field, aliases):
    value = frame[field].astype("string").str.strip().str.lower() if field in frame else pd.Series(
        pd.NA, index=frame.index, dtype="string",
    )
    return value.replace(aliases).replace("", pd.NA)


def load_data(folder):
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {folder.resolve()}")
    frame = pd.concat([pd.read_csv(path, encoding="utf-8-sig") for path in paths], ignore_index=True)
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(sorted(missing)))
    frame["episode"] = frame["episode"].astype("string").str.strip()
    frame["segment_id"] = pd.to_numeric(frame["segment_id"], errors="raise")
    frame["start_s"] = pd.to_numeric(frame["start_s"], errors="raise")
    if (frame[["episode", "segment_id", "start_s"]].isna().any().any()
            or frame["episode"].eq("").any() or not np.isfinite(frame["start_s"]).all()
            or frame["start_s"].lt(0).any()
            or frame.duplicated(["episode", "segment_id"]).any()):
        raise ValueError("Episode, segment and timestamp fields must be valid and episode/segment keys unique.")
    frame = frame.sort_values(["episode", "start_s", "segment_id"]).reset_index(drop=True)
    frame["episode_id"] = pd.factorize(frame["episode"], sort=True)[0]
    reviewed = frame["reviewed"].astype(str).str.strip().str.lower().isin({"true", "yes", "1", "1.0"})
    frame["human"] = labels_for(frame, "human_label", EMOTION_ALIASES).where(reviewed)
    frame["qwen"] = labels_for(frame, "llm_label", EMOTION_ALIASES)
    frame["human_genre"] = labels_for(frame, "genre", GENRE_ALIASES).where(reviewed)
    frame["qwen_genre"] = labels_for(frame, "llm_genre", GENRE_ALIASES)
    for field, classes in [("human", HUMAN), ("qwen", WEAK)]:
        unknown = set(frame[field].dropna()).difference(classes)
        if unknown:
            raise ValueError(f"Add a documented mapping for these {field} labels: {sorted(unknown)}")
    for field in ("human_genre", "qwen_genre"):
        if frame.groupby("episode")[field].nunique().gt(1).any():
            raise ValueError(f"{field} must have a single value per episode.")
    for field in ("transcript", "human_transcript"):
        source = frame[field] if field in frame else pd.Series(pd.NA, index=frame.index)
        frame[field] = source.fillna("").map(clean_text)
    frame["bin_min"] = (frame["start_s"] // 300).astype(int) * 5
    return frame


def get_audit(frame):
    return {
        "clips": len(frame), "episodes": int(frame["episode"].nunique()),
        "human_genres": frame["human_genre"].value_counts().to_dict(),
        "llm_genre_rows": int(frame["qwen_genre"].notna().sum()),
        "original_transcripts": int(frame["transcript"].ne("").sum()),
        "corrected_transcripts": int(frame["human_transcript"].ne("").sum()),
        "human_emotions": frame["human"].value_counts().to_dict(),
        "qwen_emotions": frame["qwen"].value_counts().to_dict(),
        "missing_human_emotion": int(frame["human"].isna().sum()),
        "missing_qwen_emotion": int(frame["qwen"].isna().sum()),
        "episode_lengths": frame.groupby("episode").size().to_dict(),
    }

# %% Corrected-transcript embeddings and cache

def design_features(frame, encoders, cache, device, *, corrected_only=False):
    variants = {}
    transcript_fields = [("human_transcript", "corrected")]
    if not corrected_only:
        transcript_fields.append(("transcript", "original"))
    for column, name in transcript_fields:
        if frame[column].ne("").any():
            variants[name] = frame[column].ne("").to_numpy()
    if not variants:
        fields = "human_transcript" if corrected_only else "human_transcript or transcript"
        raise ValueError(f"No usable text was supplied. Expected data in {fields}.")

    cache.mkdir(parents=True, exist_ok=True)
    vectors = {}
    pairs = []
    paired = np.flatnonzero(variants["corrected"] & variants["original"]) if len(variants) == 2 else []
    for encoder in encoders:
        embedder = None
        for variant, keep in variants.items():
            column = {"corrected": "human_transcript", "original": "transcript"}[variant]
            texts = frame.loc[keep, column].tolist()
            fingerprint = sha256(json.dumps(
                [encoder, ENCODERS.get(encoder), MAX_LENGTH, device, texts], ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            path = cache / f"{encoder}_{variant}_{fingerprint[:16]}.npy"
            if path.exists():
                embeddings = np.load(path, allow_pickle=False)
            else:
                print(f"Encoding {len(texts)} clips with {encoder} on {device}.", flush=True)
                if embedder is None:
                    embedder = TextEncoder(encoder, device)
                embeddings = embedder.encode(texts).astype(np.float32)
                np.save(path, embeddings)
            all_vectors = np.full((len(frame), embeddings.shape[1]), np.nan, dtype=np.float32)
            all_vectors[keep] = embeddings
            vectors[encoder, variant] = all_vectors
        if len(paired):
            before = vectors[encoder, "original"][paired]
            after = vectors[encoder, "corrected"][paired]
            distance = 1 - np.clip(np.sum(before * after, axis=1), -1, 1)
            changed = frame.loc[paired, "transcript"].ne(frame.loc[paired, "human_transcript"]).to_numpy()
            pairs.append({
                "encoder": encoder, "paired_clips": len(paired), "changed_clips": int(changed.sum()),
                "mean_cosine_distance": float(distance.mean()),
                "mean_distance_changed": float(distance[changed].mean()) if changed.any() else None,
                "median_distance_changed": float(np.median(distance[changed])) if changed.any() else None,
            })
        del embedder
    if len(variants) == 2:
        varied = dict(variants)
        paired_mask = variants["corrected"] & variants["original"]
        pair_episodes = frame.loc[paired_mask, "episode_id"].nunique()
        for form, keep in variants.items():
            if pair_episodes < 2:
                continue
            varied[form] = paired_mask
            if not np.array_equal(keep, paired_mask):
                varied[form + "_all"] = keep
                for encoder in encoders:
                    vectors[encoder, form + "_all"] = vectors[encoder, form]
        variants = varied
    return vectors, variants, pd.DataFrame(pairs)

# %% Standard learners, accuracy-independent metrics and group splits

def initialization(x, output_size, seed, hidden):
    rng = np.random.default_rng(seed)
    first = rng.normal(0, np.sqrt(2 / x.shape[1]), size=(x.shape[1], hidden))
    second = rng.normal(0, np.sqrt(2 / hidden), size=(hidden, output_size))
    return [first.astype(np.float32), np.zeros(hidden, np.float32),
            second.astype(np.float32), np.zeros(output_size, np.float32)]


def train_mlp(x, y, output_size, seed, transition=None, *, engine="torch", hidden=HIDDEN):
    parameters = initialization(x, output_size, seed, hidden)
    if engine == "torch":
        import torch
        from torch import nn

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, output_size))
        with torch.no_grad():
            for layer, weight, bias in zip((model[0], model[2]), parameters[::2], parameters[1::2]):
                layer.weight.copy_(torch.from_numpy(weight.T))
                layer.bias.copy_(torch.from_numpy(bias))
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=0.0003)
        tx = torch.from_numpy(x).to(device)
        ty = torch.from_numpy(y).long().to(device)
        matrix = None if transition is None else torch.from_numpy(transition).to(device)
        for _ in range(STEPS):
            optimizer.zero_grad()
            logits = model(tx)
            if matrix is None:
                loss = nn.functional.cross_entropy(logits, ty)
            else:
                observed = logits.softmax(dim=1) @ matrix
                loss = -observed[torch.arange(len(ty), device=device), ty].clamp_min(1e-12).log().mean()
            loss.backward()
            optimizer.step()
        return [(layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy())
                for layer in (model[0], model[2])]

    # Local diagnostic backend with the same layers, optimizer and objective.
    first_moment = [np.zeros_like(p) for p in parameters]
    second_moment = [np.zeros_like(p) for p in parameters]
    targets = np.eye(output_size, dtype=np.float32)[y]
    for step in range(1, STEPS + 1):
        w1, b1, w2, b2 = parameters
        preactivation = x @ w1 + b1
        hidden_values = np.maximum(preactivation, 0)
        probability = softmax(hidden_values @ w2 + b2, axis=1)
        if transition is None:
            delta = probability - targets
        else:
            observed = probability @ transition
            grad_prob = -(targets / np.maximum(observed, 1e-12)) @ transition.T
            delta = probability * (grad_prob - (grad_prob * probability).sum(axis=1, keepdims=True))
        delta /= len(y)
        propagated = (delta @ w2.T) * (preactivation > 0)
        grads = [x.T @ propagated, propagated.sum(axis=0),
                 hidden_values.T @ delta, delta.sum(axis=0)]
        for index, (param, gradient) in enumerate(zip(parameters, grads)):
            gradient = gradient + 0.0003 * param
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient
            second_moment[index] = 0.999 * second_moment[index] + 0.001 * gradient ** 2
            mean = first_moment[index] / (1 - 0.9 ** step)
            variance = second_moment[index] / (1 - 0.999 ** step)
            param -= 0.015 * mean / (np.sqrt(variance) + 1e-8)
    return list(zip(parameters[::2], parameters[1::2]))


def fit_model(x, y, classes, method, seed, engine, transition=None):
    if method == "majority" or (len(np.unique(y)) == 1 and method == "logreg"):
        label = Counter(y).most_common(1)[0][0]
        bias = np.full(len(classes), -100, np.float32)
        bias[classes.index(label)] = 0
        return [(np.zeros((x.shape[1], len(classes)), np.float32), bias)]
    if method != "logreg":
        encoded = np.array([classes.index(label) for label in y])
        return train_mlp(x, encoded, len(classes), seed, transition, engine=engine)
    learner = LogisticRegression(C=3, max_iter=600, class_weight="balanced", random_state=seed)
    learner.fit(x, y)
    weights = np.zeros((x.shape[1], len(classes)), dtype=np.float32)
    bias = np.full(len(classes), -100, np.float32)
    indexes = [classes.index(label) for label in learner.classes_]
    if len(indexes) == 2:
        bias[indexes[0]] = 0
        weights[:, indexes[1]], bias[indexes[1]] = learner.coef_[0], learner.intercept_[0]
    else:
        weights[:, indexes], bias[indexes] = learner.coef_.T, learner.intercept_
    return [(weights, bias)]


def probabilities(x, layers):
    for weights, bias in layers[:-1]:
        x = np.maximum(x @ weights + bias, 0)
    weights, bias = layers[-1]
    return softmax(x @ weights + bias, axis=1)


def noise_counts(frame, indexes, classes):
    paired = frame.iloc[indexes]
    paired = paired[paired["human"].isin(classes) & paired["qwen"].isin(classes)]
    return confusion_matrix(paired["human"], paired["qwen"], labels=classes)


def normalize_noise(counts, prior):
    smoothed = counts.astype(np.float32) + np.eye(len(counts), dtype=np.float32) * prior
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def noise_matrix(frame, indexes, classes):
    return normalize_noise(noise_counts(frame, indexes, classes), prior=2.0)


def score_predictions(truth, pred):
    classes = sorted(set(truth))
    _, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=classes, zero_division=0,
    )
    return {"macro_f1": float(f1.mean()), "uar": float(recall.mean()),
            "support": int(support.sum()), "scored_classes": len(classes)}


def splits(frame, indexes):
    number = frame.iloc[indexes]["episode_id"].nunique()
    if number < 2:
        return
    group = frame.iloc[indexes]["episode_id"].to_numpy()
    for tr, te in GroupKFold(n_splits=min(number, 5)).split(indexes, groups=group):
        train, test = indexes[tr], indexes[te]
        assert set(frame.iloc[train]["episode_id"]).isdisjoint(frame.iloc[test]["episode_id"])
        yield train, test


def training_noise_diagnostics(frame, variants):
    rows = []
    for version, mask in variants.items():
        for fold, (train, test) in enumerate(splits(frame, np.flatnonzero(mask)), start=1):
            counts = noise_counts(frame, train, HUMAN)
            rates = normalize_noise(counts, prior=2.0)
            held_out = " | ".join(sorted(frame.iloc[test]["episode"].unique()))
            for i, gold in enumerate(HUMAN):
                for j, weak in enumerate(HUMAN):
                    rows.append((version, fold, held_out, gold, weak, counts[i, j],
                                 counts[i].sum(), rates[i, j]))
    return pd.DataFrame(rows, columns=[
        "transcript", "fold", "held_out_episodes", "human_emotion", "qwen_emotion",
        "train_joint_count", "train_human_support", "smoothed_probability",
    ])


def configuration(classes, test_field):
    if test_field == "human_genre":
        if len(classes) >= 2:
            yield from ((method, "genre", classes) for method in ("logreg", "mlp"))
    else:
        for space, labels in (("12", HUMAN), ("7", WEAK)):
            yield from ((method, space, labels) for method in ("majority", "logreg", "mlp"))
        yield "noise_mlp", "12", HUMAN


def evaluate(frame, vectors, variants, engine, *, only_emotion=False):
    metrics, predictions = [], []
    test_fields = ["human"] if only_emotion else ["human", "human_genre"]
    for truth_field in test_fields:
        genre = truth_field == "human_genre"
        weak_field = "qwen_genre" if genre else "qwen"
        genre_classes = sorted(set(frame[truth_field].dropna()) | set(frame[weak_field].dropna()))
        if genre and frame[truth_field].nunique() < 2:
            continue
        for (encoder, variant), x in vectors.items():
            if not variants[variant].any():
                continue
            available = variants[variant].copy()
            indexes = np.flatnonzero(available)
            if len(indexes) == 0:
                continue
            folds = list(splits(frame, indexes))
            if not folds:
                continue
            for method, space, classes in configuration(genre_classes, truth_field):
                for source, field in (("Qwen", weak_field), ("Human", truth_field)):
                    if not frame.iloc[indexes][field].notna().any():
                        continue
                    training_cases = []
                    for train, test in folds:
                        tr = train[frame.iloc[train][field].isin(classes).to_numpy()]
                        te = test[frame.iloc[test][truth_field].isin(classes).to_numpy()]
                        if len(te) and len(tr):
                            transition = (
                                noise_matrix(frame, train, classes)
                                if method == "noise_mlp" and source == "Qwen" else None
                            )
                            training_cases.append((tr, te, transition))
                    for seed in SEEDS:
                        pooled = []
                        for tr, te, transition in training_cases:
                            y = frame.iloc[tr][field].to_numpy(dtype=str)
                            layers = fit_model(x[tr], y, classes, method, seed, engine, transition)
                            for row, prob in zip(te, probabilities(x[te], layers)):
                                pooled.append((row, prob))
                        if not pooled:
                            continue
                        rows = [row for row, _ in pooled]
                        by_clip = pd.DataFrame({
                            "row": rows, "truth": frame.iloc[rows][truth_field].to_numpy(dtype=str),
                            "episode_id": frame.iloc[rows]["episode_id"].to_numpy(),
                        })
                        scores = np.stack([p for _, p in pooled])
                        by_clip["prediction"] = np.asarray(classes)[scores.argmax(axis=1)]
                        predictions.append(by_clip.assign(
                            task="genre" if genre else "emotion", level="clip", encoder=encoder,
                            transcript=variant, method=method, space=space, source=source, seed=seed,
                        ))
                        for level in (("clip", "episode") if genre else ("clip",)):
                            if level == "episode":
                                episode_scores = pd.DataFrame(scores).groupby(by_clip["episode_id"]).mean()
                                pred = np.asarray(classes)[episode_scores.to_numpy().argmax(axis=1)]
                                truth = by_clip.groupby("episode_id")["truth"].first().to_numpy()
                                predictions.append(pd.DataFrame({
                                    "row": -1, "episode_id": episode_scores.index, "truth": truth,
                                    "prediction": pred, "task": "genre", "level": level,
                                    "encoder": encoder, "transcript": variant, "method": method,
                                    "space": space, "source": source, "seed": seed,
                                }))
                            else:
                                truth, pred = by_clip["truth"], by_clip["prediction"]
                            metrics.append({
                                "task": "genre" if genre else "emotion", "level": level,
                                "encoder": encoder, "transcript": variant, "method": method,
                                "space": space, "source": source, "seed": seed,
                                **score_predictions(truth, pred),
                            })
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def summary_table(metrics):
    if metrics.empty:
        return pd.DataFrame()
    keys = ["task", "level", "encoder", "transcript", "method", "space", "source"]
    return metrics.groupby(keys, as_index=False).agg(
        f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        uar_mean=("uar", "mean"), uar_sd=("uar", "std"), support=("support", "min"),
        classes=("scored_classes", "min"), runs=("seed", "nunique"),
    )


def comparison_table(summary):
    if summary.empty:
        return pd.DataFrame()
    table = summary.copy()
    table["score"] = table.apply(
        lambda r: (f"{r.f1_mean:.3f} ± {r.f1_sd:.3f} / "
                   f"{r.uar_mean:.3f} ± {r.uar_sd:.3f} (n={r.support}, k={r.classes})"), axis=1,
    )
    keys = ["task", "level", "encoder", "transcript", "method", "space"]
    return table.pivot(index=keys, columns="source", values="score").reindex(
        columns=["Qwen", "Human"],
    ).fillna("Unavailable").reset_index()


def summarize_rare_emotions(predictions, *, max_support=10):
    columns = ["encoder", "transcript", "method", "source", "seed", "emotion",
               "reference_support", "f1", "uar"]
    rows = []
    if predictions.empty:
        return pd.DataFrame(columns=columns)
    detail = predictions[(predictions["task"] == "emotion") & (predictions["space"] == "12")]
    for (_, version), group in detail.groupby(["encoder", "transcript"]):
        support = group.drop_duplicates("row")["truth"].value_counts()
        rare = sorted(support[support <= max_support].index)
        if not rare:
            continue
        for (encoder, method, source, seed), run in group.groupby(["encoder", "method", "source", "seed"]):
            _, recall, f1, n = precision_recall_fscore_support(
                run["truth"], run["prediction"], labels=rare, zero_division=0,
            )
            for label, support_count, f1_score, recall_score in zip(rare, n, f1, recall):
                if support_count:
                    rows.append((encoder, version, method, source, seed, label,
                                 support_count, f1_score, recall_score))
    return pd.DataFrame(rows, columns=columns)


def details_for_best(summary, predictions, task, level, space, output):
    if summary.empty:
        return pd.DataFrame()
    data = summary.query("task == @task and level == @level and space == @space and method != 'majority'")
    bests = []
    for source, candidates in data.groupby("source"):
        best = candidates.sort_values(["f1_mean", "uar_mean", "encoder", "method"], ascending=[
            False, False, True, True,
        ]).iloc[0]
        view = predictions[
            (predictions["task"] == task) & (predictions["level"] == level)
            & (predictions["source"] == source) & (predictions["space"] == space)
            & (predictions["encoder"] == best.encoder) & (predictions["method"] == best.method)
            & (predictions["transcript"] == best.transcript)
        ]
        classes = sorted(set(view["truth"]) | set(view["prediction"]))
        matrices, rows = [], []
        for _, run in view.groupby("seed"):
            matrices.append(confusion_matrix(run["truth"], run["prediction"], labels=classes))
            _, _, f1, support = precision_recall_fscore_support(
                run["truth"], run["prediction"], labels=classes, zero_division=0,
            )
            rows.append(pd.DataFrame({"class": classes, "f1": f1, "support": support}))
        f1 = pd.concat(rows).groupby("class").agg(
            f1_mean=("f1", "mean"), f1_sd=("f1", "std"), support=("support", "max"),
        )
        stem = f"best_{task}_{level}_{space}_{source.lower()}"
        f1.to_csv(output / f"{stem}_per_class.csv")
        matrix = pd.DataFrame(np.mean(matrices, axis=0), index=classes, columns=classes)
        matrix.to_csv(output / f"{stem}_confusion.csv", index_label="human_reference")
        plot_matrix(matrix, f"{task.title()} · {level} · {source} training", output / f"{stem}_confusion.png")
        bests.append(view[view["seed"] == SEEDS[0]])
    return pd.concat(bests, ignore_index=True) if bests else pd.DataFrame()

# %% Label agreement and descriptive plots

def plot_matrix(matrix, title, path):
    fig, ax = plt.subplots(figsize=(max(5.8, len(matrix.columns) * .55),
                                    max(4.2, len(matrix.index) * .46)))
    display = matrix.to_numpy(dtype=float)
    image = ax.imshow(np.ma.masked_invalid(display), cmap="Blues", aspect="auto")
    ax.set(xticks=range(len(matrix.columns)), yticks=range(len(matrix.index)),
           xticklabels=matrix.columns, yticklabels=matrix.index,
           xlabel="Prediction / next label", ylabel="Human reference / previous label", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    peak = np.nanmax(display) if np.isfinite(display).any() else 0
    for (i, j), value in np.ndenumerate(display):
        if np.isfinite(value) and value:
            stamp = f"{value:.0f}" if value == round(value) else f"{value:.2f}"
            ax.text(j, i, stamp, ha="center", va="center",
                    color="white" if value > 0.55 * peak else "#142a45", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=.025)
    fig.tight_layout()
    fig.savefig(path, dpi=155)
    plt.close(fig)


def analyze_agreement(frame, output):
    aligned = frame.dropna(subset=["human", "qwen"])
    shared = aligned[aligned["human"].isin(WEAK)]
    rect = pd.crosstab(aligned["human"], aligned["qwen"]).reindex(
        index=HUMAN, columns=WEAK, fill_value=0,
    )
    rect.to_csv(output / "agreement_12_by_7.csv")
    plot_matrix(rect, "Human annotations versus Qwen labels", output / "agreement_12_by_7.png")
    shared_matrix = rect.loc[list(WEAK)]
    shared_matrix.to_csv(output / "agreement_7_by_7.csv")
    plot_matrix(shared_matrix, "Agreement in the shared seven-label space", output / "agreement_7_by_7.png")
    result = {"paired": len(aligned), "shared": len(shared)}
    for name, data, labels in [("union", aligned, HUMAN), ("shared", shared, WEAK)]:
        if len(data):
            result[f"{name}_match"] = float(data["human"].eq(data["qwen"]).mean())
            score = cohen_kappa_score(data["human"], data["qwen"], labels=labels)
            result[f"{name}_kappa"] = float(score) if np.isfinite(score) else None
    if len(aligned):
        totals = rect.sum(axis=1)
        recovered = pd.Series({label: rect.at[label, label] if label in WEAK else 0 for label in HUMAN})
        pd.DataFrame({
            "human_clips": totals, "exact_qwen_matches": recovered,
            "qwen_neutral": rect["neutral"], "qwen_recall": recovered / totals.replace(0, np.nan),
        }).to_csv(output / "qwen_missed_emotions.csv", index_label="human_emotion")
    return result


def autoencoder_plots(frame, vectors, output):
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    rows = []
    for (encoder, transcript), data in vectors.items():
        if transcript.endswith("_all"):
            continue
        mask = np.isfinite(data).all(axis=1)
        if mask.sum() < 4:
            continue
        features = PCA(n_components=min(24, mask.sum() - 1, data.shape[1]),
                       random_state=SEEDS[0]).fit_transform(data[mask])
        scaled = StandardScaler().fit_transform(features)
        labels = frame.loc[mask, ["qwen", "human", "human_genre"]].fillna("unlabeled")
        for seed in SEEDS:
            model = MLPRegressor(
                hidden_layer_sizes=(32, 2, 32), activation="tanh",
                random_state=seed, max_iter=350, tol=0.0002, learning_rate_init=0.004,
            ).fit(scaled, scaled)
            rows.append({"encoder": encoder, "transcript": transcript, "seed": seed,
                         "reconstruction_mse": float(np.mean((scaled - model.predict(scaled)) ** 2))})
            if seed != SEEDS[0]:
                continue
            latent = np.tanh(scaled @ model.coefs_[0] + model.intercepts_[0])
            latent = np.tanh(latent @ model.coefs_[1] + model.intercepts_[1])
            fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
            for ax, (key, title) in zip(
                axes, [("qwen", "Qwen emotion"), ("human", "Human emotion"), ("human_genre", "Human genre")],
            ):
                for i, (value, members) in enumerate(labels.groupby(key)):
                    points = latent[labels.index.get_indexer(members.index)]
                    ax.scatter(points[:, 0], points[:, 1], s=14, alpha=.62, label=value,
                               color=plt.cm.tab20(i % 20))
                ax.set(title=title, xlabel="Latent coordinate 1", ylabel="Latent coordinate 2")
                ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.15))
            fig.suptitle(f"Two-dimensional autoencoder · {encoder} · {transcript}")
            fig.tight_layout(rect=(0, .04, 1, .97))
            fig.savefig(output / f"autoencoder_{encoder}_{transcript}.png", dpi=155)
            plt.close(fig)
    auto = pd.DataFrame(rows)
    if not auto.empty:
        auto.groupby(["encoder", "transcript"])["reconstruction_mse"].agg(["mean", "std"]).to_csv(
            output / "autoencoder_reconstruction.csv",
        )
    return auto

# %% Emotion trajectories and transition analysis

def episode_bins(frame, labels, class_names):
    labeled = frame.dropna(subset=["human_genre", labels])
    counts = labeled.groupby(["human_genre", "episode_id", "bin_min", labels]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=class_names, fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).reset_index()


def bootstrap_trend(shares, class_names):
    rng = np.random.default_rng(SEEDS[0])
    rows = []
    for (genre, minute), group in shares.groupby(["human_genre", "bin_min"]):
        values = group[list(class_names)].to_numpy()
        n_episodes = len(values)
        mean = values.mean(axis=0)
        low = high = np.full(len(class_names), np.nan)
        if n_episodes >= 2:
            boot = values[rng.integers(n_episodes, size=(2000, n_episodes))].mean(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        for label, mu, lo, hi in zip(class_names, mean, low, high):
            rows.append((genre, minute, label, n_episodes, mu, lo, hi))
    return pd.DataFrame(rows, columns=["genre", "minute", "emotion", "episodes", "share", "lo", "hi"])


def safe_stem(genre):
    return re.sub(r"[^a-z0-9]+", "_", genre.lower()).strip("_")


def trend_plot(trends, genre, output):
    fixed_colors = {"neutral": "#44526d", "anger": "#b92b2a", "sad": "#4169bd",
                    "hopeful": "#16875b", "contempt": "#7c4ba6", "fear": "#b16b18"}
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.5), sharex=True, sharey=True)
    for ax, (source, subset) in zip(axes, list(trends.groupby("source", sort=False))):
        for i, (label, rows) in enumerate(subset.groupby("emotion")):
            if rows["share"].max() == 0:
                continue
            color = fixed_colors.get(label, plt.cm.tab20(i % 20))
            ax.plot(rows["minute"], rows["share"], "o-", color=color, lw=1.6, ms=3, label=label)
            ax.fill_between(rows["minute"], rows["lo"], rows["hi"], color=color, alpha=.13)
        ax.set(title=f"{source} labels", ylabel="Mean clip share", ylim=(0, 1.05))
        ax.legend(loc="upper right", fontsize=7, ncol=4)
    axes[-1].set_xlabel("Start of 5-minute bin (min)")
    fig.suptitle(f"Emotion trends · {genre.title()}")
    fig.tight_layout()
    fig.savefig(output / f"trends_{safe_stem(genre)}.png", dpi=155)
    plt.close(fig)


def transition_tables(frame, label, classes, output):
    for genre, subset in frame.dropna(subset=["human_genre"]).groupby("human_genre"):
        by_episode = subset.groupby("episode_id")
        next_label = by_episode[label].shift(-1)
        contiguous = by_episode["segment_id"].shift(-1).sub(subset["segment_id"]).eq(1)
        valid = subset[label].notna() & next_label.notna() & contiguous
        matrix = pd.crosstab(subset.loc[valid, label], next_label[valid]).reindex(
            index=classes, columns=classes, fill_value=0,
        )
        counts_path = output / f"transition_{label}_{safe_stem(genre)}"
        matrix.to_csv(counts_path.with_name(counts_path.name + "_counts.csv"))
        rates = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
        rates.to_csv(counts_path.with_suffix(".csv"))
        plot_matrix(rates, f"{genre.title()} · {label} next emotion", counts_path.with_suffix(".png"))


def compare_genres(shares):
    # Predefined outcome: change in neutral share per five-minute step over the first 30 minutes.
    slopes = []
    for (genre, episode), group in shares[shares["bin_min"] < 30].groupby(["human_genre", "episode_id"]):
        if len(group) >= 3:
            rate = np.polyfit(group["bin_min"] / 5, group["neutral"], 1)[0]
            slopes.append((genre, episode, rate))
    data = pd.DataFrame(slopes, columns=["genre", "episode", "slope"])
    counts = data["genre"].value_counts()
    choices = counts[counts >= 2].rename_axis("genre").reset_index(name="n").sort_values(
        ["n", "genre"], ascending=[False, True],
    )
    if len(choices) < 2:
        return {"status": "Unavailable: fewer than two genres with two eligible episodes each."}
    a, b = choices["genre"].tolist()[:2]
    first = data.loc[data["genre"] == a, "slope"].to_numpy()
    second = data.loc[data["genre"] == b, "slope"].to_numpy()
    pooled = np.r_[first, second]
    effect = first.mean() - second.mean()
    n = len(first)
    total = comb(len(pooled), n)
    exact = total <= 10000
    rng = np.random.default_rng(SEEDS[0])
    samples = (combinations(range(len(pooled)), n) if exact
               else (rng.choice(len(pooled), n, replace=False) for _ in range(9999)))
    extreme = 0
    for sample in samples:
        selected = np.asarray(sample)
        first_sum = pooled[selected].sum()
        difference = first_sum / n - (pooled.sum() - first_sum) / len(second)
        extreme += abs(difference) >= abs(effect) - 1e-12
    return {"status": "run", "genre_a": a, "genre_b": b, "n_a": n, "n_b": len(second),
            "mean_slope_difference": float(effect),
            "p_value": extreme / total if exact else (extreme + 1) / 10000,
            "permutations": total if exact else 9999}


def time_trends(frame, output):
    tables, tests = [], {}
    for field, classes, source in (("qwen", WEAK, "Qwen"), ("human", HUMAN, "Human")):
        shares = episode_bins(frame, field, classes)
        trend = bootstrap_trend(shares, classes).assign(source=source)
        tables.append(trend)
        tests[source] = compare_genres(shares)
        transition_tables(frame, field, classes, output)
    trends = pd.concat(tables, ignore_index=True)
    trends.to_csv(output / "trend_shares.csv", index=False)
    for genre, genre_data in trends.groupby("genre"):
        trend_plot(genre_data, genre, output)
    common = frame.dropna(subset=["human", "qwen"])
    # Use all paired clips as the denominator, preserving human-only labels in their own rows.
    human = bootstrap_trend(episode_bins(common, "human", HUMAN), HUMAN)
    qwen = bootstrap_trend(episode_bins(common, "qwen", HUMAN), HUMAN)
    compare = human.merge(qwen, on=["genre", "minute", "emotion"], suffixes=("_human", "_qwen"))
    compare["human_minus_qwen"] = compare["share_human"] - compare["share_qwen"]
    compare["abs_gap"] = compare["human_minus_qwen"].abs()
    compare = compare.sort_values("abs_gap", ascending=False)
    compare.to_csv(output / "paired_trend_gaps.csv", index=False)
    return trends, tests, compare

# %% Reproducible export and run

def save_errors(frame, best, output, task):
    if best.empty:
        return pd.DataFrame()
    errors = best[best["prediction"] != best["truth"]].copy()
    if (errors["row"] >= 0).all():
        for key in ["episode", "segment_id", "start_s", "human_transcript", "qwen"]:
            errors[key] = frame.iloc[errors["row"]][key].to_numpy()
    errors.to_csv(output / f"misclassified_{task}.csv", index=False)
    return errors


def export_app(frame, vectors, variants, engine, app_dir, output):
    if frame["episode_id"].nunique() < 3:
        return {"status": "Need at least three episodes for internal selection and an app holdout."}
    holdout = int(frame["episode_id"].max())
    pool_mask = frame["episode_id"].ne(holdout).to_numpy()
    outer_train = frame.loc[pool_mask].reset_index(drop=True)
    training_vectors = {key: value[pool_mask] for key, value in vectors.items()}
    training_variants = {key: mask[pool_mask] for key, mask in variants.items()}
    with threadpool_limits(limits=1):
        metrics, _ = evaluate(outer_train, training_vectors, training_variants, engine, only_emotion=True)
        ranked = summary_table(metrics)
        if ranked.empty:
            return {"status": "Model selection could not be performed inside the app training partition."}
        candidates = ranked[(ranked["space"] == "12") & (ranked["level"] == "clip")
                            & (ranked["method"] != "majority")]
        if candidates.empty:
            return {"status": "No eligible emotion model for the app."}
        best = candidates.sort_values(
            ["f1_mean", "uar_mean", "encoder", "method", "source", "transcript"],
            ascending=[False, False, True, True, True, True],
        ).iloc[0]
        key = (best.encoder, best.transcript)
        field = {"Human": "human", "Qwen": "qwen"}[best.source]
        train = np.flatnonzero(pool_mask & variants[best.transcript] & frame[field].isin(HUMAN).to_numpy())
        test = np.flatnonzero(~pool_mask & variants[best.transcript] & frame["human"].notna().to_numpy())
        if not len(train) or not len(test):
            return {"status": "The selected text variant is unavailable in the app holdout or training set."}
        transition = noise_matrix(frame, train, HUMAN) if best.method == "noise_mlp" and field == "qwen" else None
        layers = fit_model(vectors[key][train], frame.iloc[train][field].to_numpy(dtype=str),
                           HUMAN, best.method, SEEDS[0], engine, transition)
    app_dir.mkdir(parents=True, exist_ok=True)
    path = app_dir / "model.npz"
    np.savez_compressed(
        path, encoder=np.array(best.encoder), labels=np.array(HUMAN), layers=np.array(len(layers)),
        **{name: value for i, (w, b) in enumerate(layers) for name, value in [(f"w{i}", w), (f"b{i}", b)]},
    )
    field = "transcript" if best.transcript.startswith("original") else "human_transcript"
    test_input = frame.iloc[test][["start_s", field]].rename(columns={field: "transcript"})
    start = perf_counter()
    model = EmotionPredictor(path)
    predictions, certainty = model.predict(test_input["transcript"].tolist())
    elapsed = perf_counter() - start
    benchmark_text = test_input["transcript"].tolist()
    benchmark_text = (benchmark_text * ((149 // len(benchmark_text)) + 1))[:150]
    start = perf_counter()
    model.predict(benchmark_text)
    elapsed_150 = perf_counter() - start
    in_memory = np.asarray(HUMAN)[probabilities(vectors[key][test], layers).argmax(axis=1)]
    match = float(np.mean(in_memory == predictions))
    holdout_scores = score_predictions(frame.iloc[test]["human"].to_numpy(dtype=str), predictions)
    test_input.to_csv(output / "app_holdout_input.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"start_s": test_input["start_s"], "truth": frame.iloc[test]["human"].to_numpy(),
                  "prediction": predictions, "confidence": certainty}).to_csv(
        output / "app_holdout_predictions.csv", index=False,
    )
    return {
        "status": "local export and held-out CPU prediction tested",
        "episode": str(frame.iloc[test[0]]["episode"]), "encoder": best.encoder,
        "method": best.method, "training_targets": best.source, "transcript": best.transcript,
        "training_episodes": int(frame.iloc[train]["episode_id"].nunique()),
        "train_clips": len(train), "outer_test_clips": len(test),
        "inner_cv_f1_mean": float(best.f1_mean), "cpu_seconds_cold": elapsed,
        "cpu_seconds_150_warm": elapsed_150,
        "evaluation_vs_app_prediction_agreement": match, "holdout": holdout_scores,
        "public_url": None,
    }


def run(folder, output, app_dir, mode, *, corrected_only=False, progress=print):
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    frame = load_data(folder)
    audit = get_audit(frame)
    progress(f"Dataset: {audit['clips']} clips, {audit['episodes']} episodes, "
             f"{len(audit['human_genres'])} human genres.")
    if mode == "course":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        encoders, engine = ("xlmr", "minilm"), "torch"
    else:
        encoders, engine, device = ("char_hash", "word_hash"), "numpy", "cpu"
    with threadpool_limits(limits=1):
        vectors, variants, correction = design_features(
            frame, encoders, output / "cache", device, corrected_only=corrected_only,
        )
        audit["encoders"] = {f"{enc}/{variant}": int(x.shape[1]) for (enc, variant), x in vectors.items()}
        agreement = analyze_agreement(frame, output)
        auto = autoencoder_plots(frame, vectors, output)
        progress("Saved label agreement and autoencoder plots.")
        metrics, predictions = evaluate(frame, vectors, variants, engine)
        summary = summary_table(metrics)
        best_emotion = details_for_best(summary, predictions, "emotion", "clip", "12", output)
        best_genre = details_for_best(summary, predictions, "genre", "episode", "genre", output)
        details_for_best(summary, predictions, "genre", "clip", "genre", output)
        errors = save_errors(frame, best_emotion, output, "emotion")
        save_errors(frame, best_genre, output, "genre")
        trend, permutation, gaps = time_trends(frame, output)
        progress("Saved grouped model scores, transitions and time trends.")
        app = export_app(frame, vectors, variants, engine, app_dir, output)
    compare = comparison_table(summary)
    noise = training_noise_diagnostics(frame, variants)
    rare = summarize_rare_emotions(predictions)
    coverage = (
        frame.groupby(["episode", "human_genre", "qwen_genre"], dropna=False)
        .size().rename("clips").reset_index()
    )
    for name, data in [
        ("seed_metrics", metrics), ("model_summary", summary), ("model_comparison", compare),
        ("oof_predictions", predictions), ("transcript_effect", correction),
        ("autoencoder_seeds", auto), ("noise_matrices_by_fold", noise),
        ("rare_emotion_scores", rare), ("genre_coverage", coverage),
    ]:
        data.to_csv(output / f"{name}.csv", index=False)
    notes = {
        "mode": mode, "device": device, "encoder_precision": "float16" if device == "cuda" else "float32",
        "seeds": SEEDS, "audit": audit, "agreement": agreement,
        "permutation": permutation, "app": app,
        "genre_blocked": frame["human_genre"].nunique() < 2,
        "qwen_genre_blocked": not frame["qwen_genre"].notna().any(),
        "transcript_comparison": (
            "skipped by scope" if corrected_only else ("unavailable" if correction.empty else "run")
        ),
        "elapsed_seconds": perf_counter() - started,
    }
    (output / "run_summary.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
    progress(f"Completed in {notes['elapsed_seconds']:.1f} seconds. Results written to {output.resolve()}.")
    return {"status": notes, "comparison": compare, "errors": errors, "correction": correction,
            "trends": trend, "trend_gaps": gaps, "noise": noise, "rare": rare}

# %% Execute the experiments

run_result = run(DATA_DIR, RESULTS_DIR, APP_DIR, RUN_MODE, corrected_only=True)
from IPython.display import Image, display
run_result['status']

# %% Held-out results and genre coverage

display(run_result["comparison"])
print("Transcript comparison:", run_result["status"]["transcript_comparison"])
display(pd.read_csv(RESULTS_DIR / "genre_coverage.csv").assign(
    episode=lambda data: data["episode"].str.split("_").str[0],
))
if run_result["status"]["genre_blocked"]:
    print("The four reference episodes share one genre. Multiclass genre scores are unavailable.")
if run_result["status"]["qwen_genre_blocked"]:
    print("The CSVs have no Qwen genre annotations.")

# %% Agreement, per-class F1 and autoencoder visualizations

display(pd.read_csv(RESULTS_DIR / "qwen_missed_emotions.csv"))
for pattern in ("agreement_12_by_7.png", "best_emotion_clip_12_*_per_class.csv",
                "best_genre_*_per_class.csv", "best_*_confusion.png", "autoencoder_*.png"):
    for item in sorted(RESULTS_DIR.glob(pattern)):
        print(item.name)
        display(pd.read_csv(item) if item.suffix == ".csv" else Image(filename=str(item), width=720))

# %% Noise matrix diagnostics and rare emotions

noise = run_result["noise"]
display(noise.query("qwen_emotion == 'neutral' and human_emotion != 'neutral'").head(16))
rare = run_result["rare"]
if not rare.empty:
    keys = ["encoder", "transcript", "method", "source"]
    seed_scores = rare.groupby(keys + ["seed"], as_index=False).agg(f1=("f1", "mean"), uar=("uar", "mean"))
    rare_table = seed_scores.groupby(keys).agg(f1=("f1", "mean"), f1_sd=("f1", "std"),
                                               uar=("uar", "mean"), uar_sd=("uar", "std"))
    display(rare_table.unstack("source"))

# %% Trends, intervals and transitions

display(run_result["trend_gaps"][["genre","minute","emotion","episodes_human","human_minus_qwen"]].head(10))
print(json.dumps(run_result["status"]["permutation"], indent=2))
for pattern in ("trends_*.png", "transition_*.png"):
    for item in sorted(RESULTS_DIR.glob(pattern)):
        display(Image(filename=str(item), width=660))

# %% App package and held-out demo

APP_DIR.mkdir(parents=True, exist_ok=True)
if RUN_MODE == "course" or not (APP_DIR / "app.py").is_file():
    (APP_DIR / "inference.py").write_text('"""Text encoders and portable, array-only emotion inference."""\n\nfrom pathlib import Path\nimport unicodedata\n\nimport numpy as np\nfrom scipy.special import softmax\nfrom sklearn.feature_extraction.text import HashingVectorizer\n\n\nENCODERS = {\n    "xlmr": "FacebookAI/xlm-roberta-base",\n    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",\n}\nMAX_LENGTH = 128\nBATCH_SIZE = 16\nHASH_DIM = 2048\n\n\ndef clean_text(text):\n    return " ".join(unicodedata.normalize("NFC", str(text)).split())\n\n\nclass TextEncoder:\n    def __init__(self, name, device="cpu"):\n        self.name = name\n        self.device = device\n        if name in ("char_hash", "word_hash"):\n            options = (\n                {"analyzer": "char", "ngram_range": (2, 5)}\n                if name == "char_hash"\n                else {"tokenizer": str.split, "token_pattern": None, "ngram_range": (1, 2)}\n            )\n            self.vectorizer = HashingVectorizer(\n                n_features=HASH_DIM, alternate_sign=False, lowercase=False,\n                norm="l2", dtype=np.float32, **options,\n            )\n        else:\n            import torch\n            from transformers import AutoModel, AutoTokenizer\n\n            self.torch = torch\n            if device == "cpu":\n                torch.set_num_threads(min(torch.get_num_threads(), 4))\n            self.tokenizer = AutoTokenizer.from_pretrained(ENCODERS[name])\n            dtype = torch.float16 if device == "cuda" else torch.float32\n            self.model = AutoModel.from_pretrained(ENCODERS[name], torch_dtype=dtype)\n            self.model.to(device).eval()\n\n    def encode_batch(self, texts):\n        texts = [clean_text(text) for text in texts]\n        if self.name in ("char_hash", "word_hash"):\n            return self.vectorizer.transform(texts).toarray()\n        tokens = self.tokenizer(\n            texts, padding=True, truncation=True, max_length=MAX_LENGTH,\n            return_tensors="pt",\n        ).to(self.device)\n        with self.torch.inference_mode():\n            states = self.model(**tokens).last_hidden_state.float()\n            mask = tokens["attention_mask"].unsqueeze(-1)\n            pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)\n            return self.torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()\n\n    def encode(self, texts, on_batch=None):\n        batches = []\n        for start in range(0, len(texts), BATCH_SIZE):\n            end = min(start + BATCH_SIZE, len(texts))\n            batches.append(self.encode_batch(texts[start:end]))\n            if on_batch is not None:\n                on_batch(end, len(texts))\n        return np.concatenate(batches)\n\n\nclass EmotionPredictor:\n    def __init__(self, model_path):\n        with np.load(Path(model_path), allow_pickle=False) as artifact:\n            self.labels = artifact["labels"]\n            self.weights = [artifact[f"w{i}"] for i in range(int(artifact["layers"]))]\n            self.biases = [artifact[f"b{i}"] for i in range(len(self.weights))]\n            self.encoder = TextEncoder(str(artifact["encoder"]))\n\n    def predict(self, texts, on_batch=None):\n        vector = self.encoder.encode(texts, on_batch)\n        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):\n            vector = np.maximum(vector @ weight + bias, 0)\n        scores = softmax(vector @ self.weights[-1] + self.biases[-1], axis=1)\n        indexes = scores.argmax(axis=1)\n        return self.labels[indexes], scores[np.arange(len(indexes)), indexes]\n', encoding="utf-8")
    (APP_DIR / "app.py").write_text('from pathlib import Path\nfrom time import perf_counter\n\nimport altair as alt\nimport numpy as np\nimport pandas as pd\nimport streamlit as st\n\nfrom inference import EmotionPredictor\n\n\ndef read_episode(file):\n    frame = pd.read_csv(file, encoding="utf-8-sig")\n    missing = {"start_s", "transcript"} - set(frame.columns)\n    if missing:\n        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)) + ".")\n    if frame.empty:\n        raise ValueError("The CSV contains no clips.")\n    frame["start_s"] = pd.to_numeric(frame["start_s"], errors="coerce")\n    invalid_time = ~np.isfinite(frame["start_s"]) | (frame["start_s"] < 0)\n    if invalid_time.any():\n        raise ValueError("Every start_s value must be a finite, non-negative number.")\n    frame["transcript"] = frame["transcript"].fillna("").astype(str).str.strip()\n    if frame["transcript"].eq("").any():\n        raise ValueError("Every clip must have a transcript.")\n    return frame.sort_values("start_s", kind="stable").reset_index(drop=True)\n\n\ndef trend_data(predictions):\n    frame = predictions.assign(start_min=predictions["start_s"] / 60)\n    frame["bin_min"] = (frame["start_min"] // 5).astype(int) * 5\n    counts = pd.crosstab(frame["bin_min"], frame["predicted_emotion"])\n    shares = counts.div(counts.sum(axis=1), axis=0).reset_index()\n    return frame, shares.melt(id_vars="bin_min", var_name="emotion", value_name="share")\n\n\ndef charts(predictions):\n    frame, shares = trend_data(predictions)\n    trend = (\n        alt.Chart(shares).mark_line(point=True).encode(\n            x=alt.X("bin_min:Q", title="5-minute bin start (min)"),\n            y=alt.Y("share:Q", title="Share of clips", axis=alt.Axis(format="%"),\n                    scale=alt.Scale(domain=[0, 1])),\n            color=alt.Color("emotion:N", title="Emotion"),\n            tooltip=[alt.Tooltip("bin_min:Q", title="Start (min)"), "emotion:N",\n                     alt.Tooltip("share:Q", format=".1%")],\n        ).properties(height=230)\n    )\n    timeline = (\n        alt.Chart(frame[["start_min", "predicted_emotion", "confidence"]])\n        .mark_circle(size=55, opacity=0.8).encode(\n            x=alt.X("start_min:Q", title="Episode time (min)"),\n            y=alt.Y("predicted_emotion:N", title=None),\n            color=alt.Color("predicted_emotion:N", legend=None),\n            tooltip=[alt.Tooltip("start_min:Q", format=".2f", title="Time (min)"),\n                     alt.Tooltip("predicted_emotion:N", title="Emotion"),\n                     alt.Tooltip("confidence:Q", format=".1%")],\n        ).properties(height=190)\n    )\n    return trend, timeline\n\n\n@st.cache_resource\ndef load_model():\n    return EmotionPredictor(Path(__file__).with_name("model.npz"))\n\n\ndef main():\n    st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")\n    st.title("Urdu Podcast Emotions")\n    st.caption("Upload an episode CSV with start_s and transcript columns.")\n    uploaded = st.file_uploader("Transcribed episode", type="csv")\n    if uploaded is None:\n        return\n    try:\n        data = read_episode(uploaded)\n    except (ValueError, UnicodeError) as error:\n        st.error(str(error))\n        return\n\n    if st.session_state.get("episode_bytes") != uploaded.getvalue():\n        progress = st.progress(0, "Loading emotion model")\n        start = perf_counter()\n        try:\n            model = load_model()\n            labels, scores = model.predict(\n                data["transcript"].tolist(),\n                lambda done, total: progress.progress(\n                    done / total, f"Processed {done:,} of {total:,} clips",\n                ),\n            )\n        except (OSError, ImportError, RuntimeError) as error:\n            progress.empty()\n            st.error(f"The emotion model could not be loaded. {error}")\n            return\n        elapsed = perf_counter() - start\n        st.session_state["predictions"] = data.assign(\n            predicted_emotion=labels, confidence=scores,\n        )\n        st.session_state["elapsed"] = elapsed\n        st.session_state["episode_bytes"] = uploaded.getvalue()\n        progress.empty()\n\n    predictions = st.session_state["predictions"]\n    st.caption(f"{len(predictions):,} clips processed in {st.session_state[\'elapsed\']:.2f} seconds")\n    st.subheader("Emotion trends")\n    trend, timeline = charts(predictions)\n    st.altair_chart(trend, width="stretch")\n    st.subheader("Clip timeline")\n    st.altair_chart(timeline, width="stretch")\n    st.subheader("Clip predictions")\n    st.dataframe(predictions, hide_index=True, width="stretch")\n    st.download_button(\n        "Download predictions", predictions.to_csv(index=False).encode("utf-8-sig"),\n        file_name="emotion_predictions.csv", mime="text/csv",\n    )\n\n\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
    requirements = 'streamlit==1.52.1\naltair==6.0.0\nnumpy>=1.26,<3\npandas>=2.2,<3\nscikit-learn>=1.5,<2\nscipy>=1.12,<2\n# Enable these lines after exporting a transformer model.\n# torch>=2.6,<3\n# transformers>=4.49,<5\n# sentencepiece>=0.2,<1\n'
    if run_result["status"]["app"].get("encoder") in ENCODERS:
        requirements = requirements.replace("# torch", "torch").replace("# transformers", "transformers").replace("# sentencepiece", "sentencepiece")
    (APP_DIR / "requirements.txt").write_text(requirements, encoding="utf-8")
from zipfile import ZIP_DEFLATED, ZipFile
bundle = RESULTS_DIR.parent / ("Streamlit_App_Course.zip" if RUN_MODE == "course" else "Streamlit_App.zip")
members = ["app.py", "inference.py", "requirements.txt", "model.npz"]
if all((APP_DIR / name).is_file() for name in members):
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        for name in members:
            archive.write(APP_DIR / name, arcname=name)
    print("Deployment archive:", bundle.resolve())
print(json.dumps(run_result["status"]["app"], indent=2))
if (RESULTS_DIR / "app_screenshot.png").exists():
    display(Image(filename=str(RESULTS_DIR / "app_screenshot.png"), width=650))

# %% Error analysis and limitations

errors = run_result["errors"]
if not errors.empty:
    view = errors.query("source == 'Human'").sort_values(["truth", "episode", "segment_id"])
    display(view.groupby("truth").head(2)[["episode", "segment_id", "truth", "prediction", "qwen"]])

# %% Download the run results

def make_course_archive(result_dir, app_archive, output):
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(result_dir.iterdir()):
            if path.is_file() and path.suffix in {".csv", ".json", ".png"}:
                archive.write(path, arcname=f"results_course/{path.name}")
        if app_archive.is_file():
            archive.write(app_archive, arcname=app_archive.name)
    return output

if RUN_MODE == "course":
    course_archive = make_course_archive(RESULTS_DIR, bundle, RESULTS_DIR.parent / "Phase_Two_Colab_Output.zip")
    print("Results archive:", course_archive.resolve())
    if IN_COLAB:
        colab_files.download(str(course_archive))
else:
    print("The combined results archive is generated in course mode.")

# %% Optional public viva demo

START_PUBLIC_DEMO = False  # Change to True and run this cell to start the demo.

if START_PUBLIC_DEMO:
    import re
    from time import monotonic, sleep
    from urllib.request import urlopen
    from IPython.display import Markdown

    if not IN_COLAB or RUN_MODE != "course" or not (APP_DIR / "model.npz").is_file():
        raise RuntimeError("Finish running the notebook in Colab before starting the demo.")

    for process in ("demo_web", "demo_tunnel"):
        previous = globals().get(process)
        if previous is not None and previous.poll() is None:
            previous.terminate()
            previous.wait(timeout=8)

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r",
                           str(APP_DIR / "requirements.txt")])
    binary = Path("/content/cloudflared")
    if not binary.is_file():
        subprocess.check_call([
            "curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "90",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "--output", str(binary),
        ])
        binary.chmod(0o755)
    demo_origin = "http://127.0.0.1:8501"
    web_log = Path("/content/phase2-streamlit.log")
    tunnel_log = Path("/content/phase2-tunnel.log")
    demo_web = demo_tunnel = None

    def wait_for_demo(check, process, seconds, log):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            if process.poll() is not None:
                break
            try:
                result = check()
                if result:
                    return result
            except OSError:
                pass
            sleep(1)
        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1800:])

    def healthy():
        with urlopen(demo_origin + "/_stcore/health", timeout=2) as response:
            return response.read() == b"ok"

    def tunnel_address():
        match = re.search(r"https://[a-z0-9-]+[.]trycloudflare[.]com",
                          tunnel_log.read_text(encoding="utf-8", errors="replace"))
        return match.group(0) if match else None

    try:
        with web_log.open("w", encoding="utf-8") as log:
            demo_web = subprocess.Popen([
                sys.executable, "-m", "streamlit", "run", str(APP_DIR / "app.py"),
                "--server.address", "127.0.0.1", "--server.port", "8501", "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ], stdout=log, stderr=subprocess.STDOUT)
        wait_for_demo(healthy, demo_web, 30, web_log)
        with tunnel_log.open("w", encoding="utf-8") as log:
            demo_tunnel = subprocess.Popen(
                [str(binary), "tunnel", "--protocol", "http2", "--url", demo_origin],
                stdout=log, stderr=subprocess.STDOUT,
            )
        public_url = wait_for_demo(tunnel_address, demo_tunnel, 55, tunnel_log)
        display(Markdown(f"[Open the Streamlit app]({public_url})"))
    except BaseException:
        for process in (demo_tunnel, demo_web):
            if process is not None and process.poll() is None:
                process.terminate()
        raise
else:
    print("Public demo disabled. The trained app is available in the deployment ZIP.")
