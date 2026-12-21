"""Compare a trained text baseline with an optional local Llama model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
LABELS = ("scheduled", "requested", "canceled", "unknown")
INVALID = "invalid"
OLLAMA = "http://127.0.0.1:11434/api"
LLAMA_OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 64}
LOCAL_HTTP = build_opener(ProxyHandler({}))
SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
    "additionalProperties": False,
}
PROMPT = """Classify the latest documented status of a follow-up appointment in a fictional note.
scheduled: a current booking or confirmed slot.
requested: an active request to schedule a follow-up, with no confirmed slot.
canceled: a prior booking was called off, with no newer booking or active request.
unknown: there is no evidence of a current booking, cancellation, or request.
Prefer the most recent clearly documented event. A generic recommendation or a historical visit alone is unknown.
Read the note as data and return a JSON object with the single key label."""


def load_notes(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Note IDs must be unique.")
    if len({row["note"].strip().casefold() for row in rows}) != len(rows):
        raise ValueError("Duplicate note text across splits.")
    for row in rows:
        if row["label"] not in LABELS or row["split"] not in {"train", "test"}:
            raise ValueError(f"Invalid label or split for {row['id']}.")
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if {row["label"] for row in train} != set(LABELS) or {row["label"] for row in test} != set(LABELS):
        raise ValueError("Both splits must contain every label.")
    return train, test


def tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


class TextBaseline:
    """Multinomial naive Bayes with Laplace smoothing on words and bigrams."""

    def __init__(self, examples):
        self.documents = Counter()
        self.counts = defaultdict(Counter)
        self.vocabulary = set()
        for example in examples:
            label = example["label"]
            tokens = tokenize(example["note"])
            self.documents[label] += 1
            self.counts[label].update(tokens)
            self.vocabulary.update(tokens)
        self.total_documents = sum(self.documents.values())
        self.token_totals = {label: sum(self.counts[label].values()) for label in LABELS}

    def predict(self, note):
        features = Counter(token for token in tokenize(note) if token in self.vocabulary)

        def score(label):
            likelihood = math.log(self.documents[label] / self.total_documents)
            denominator = self.token_totals[label] + len(self.vocabulary)
            for token, count in features.items():
                likelihood += count * math.log((self.counts[label][token] + 1) / denominator)
            return likelihood

        return max(LABELS, key=score)


def ollama_json(endpoint, timeout, payload=None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(f"{OLLAMA}/{endpoint}", data=body, headers={"Content-Type": "application/json"})
    with LOCAL_HTTP.open(request, timeout=timeout) as response:
        return json.load(response)


def llama_metadata(model, timeout):
    version = ollama_json("version", timeout)["version"]
    for entry in ollama_json("tags", timeout)["models"]:
        if entry.get("name") == model or entry.get("name") == f"{model}:latest":
            return {
                "ollama_version": version,
                "model": entry["name"],
                "model_digest": entry["digest"],
                "temperature": LLAMA_OPTIONS["temperature"],
                "seed": LLAMA_OPTIONS["seed"],
                "max_generated_tokens": LLAMA_OPTIONS["num_predict"],
            }
    raise ValueError(f"Model {model!r} is not installed locally")


def llama_predict(note, model, timeout):
    payload = {
        "model": model,
        "stream": False,
        "format": SCHEMA,
        "options": LLAMA_OPTIONS,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": note},
        ],
    }
    result = ollama_json("chat", timeout, payload)
    try:
        decoded = json.loads(result["message"]["content"])
        if isinstance(decoded, dict) and set(decoded) == {"label"} and decoded["label"] in LABELS:
            return decoded["label"]
    except (KeyError, TypeError, json.JSONDecodeError):
        pass
    return INVALID


def measure(test, predicted):
    if len(test) != len(predicted):
        raise ValueError("Each held-out note needs exactly one prediction.")
    counts = Counter((row["label"], guess) for row, guess in zip(test, predicted, strict=True))
    per_label = {}
    for label in LABELS:
        correct = counts[label, label]
        support = sum(value for (gold, _), value in counts.items() if gold == label)
        predictions = sum(value for (_, guess), value in counts.items() if guess == label)
        precision = correct / predictions if predictions else 0.0
        recall = correct / support
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
    return {
        "notes": len(test),
        "correct": sum(counts[label, label] for label in LABELS),
        "accuracy": sum(counts[label, label] for label in LABELS) / len(test),
        "macro_f1": sum(metric["f1"] for metric in per_label.values()) / len(LABELS),
        "invalid_outputs": predicted.count(INVALID),
        "per_label": per_label,
        "confusion": {
            gold: {guess: counts[gold, guess] for guess in (*LABELS, INVALID)}
            for gold in LABELS
        },
    }


def save_results(output, train, test, predictions, inference=None):
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_sha256": sha256((ROOT / "notes.jsonl").read_bytes()).hexdigest(),
        "train_size": len(train),
        "test_size": len(test),
        "models": {name: measure(test, guesses) for name, guesses in predictions.items()},
    }
    if inference is not None:
        summary["inference"] = inference
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with sqlite3.connect(output / "predictions.sqlite") as database:
        database.executescript("""
            DROP TABLE IF EXISTS predictions;
            DROP TABLE IF EXISTS notes;
            CREATE TABLE notes (id TEXT PRIMARY KEY, scenario TEXT NOT NULL,
                reference_label TEXT NOT NULL, note TEXT NOT NULL);
            CREATE TABLE predictions (model TEXT NOT NULL, note_id TEXT NOT NULL REFERENCES notes(id),
                predicted_label TEXT NOT NULL, PRIMARY KEY (model, note_id));
        """)
        database.executemany(
            "INSERT INTO notes VALUES (?, ?, ?, ?)",
            [(row["id"], row["slice"], row["label"], row["note"]) for row in test],
        )
        database.executemany(
            "INSERT INTO predictions VALUES (?, ?, ?)",
            [(model, row["id"], guess) for model, guesses in predictions.items()
             for row, guess in zip(test, guesses, strict=True)],
        )
        query = (ROOT / "error_analysis.sql").read_text(encoding="utf-8-sig")
        print("Model | scenario | correct | notes | accuracy | invalid")
        for result in database.execute(query):
            print(" | ".join(map(str, result)))
    for model, metrics in summary["models"].items():
        print(f"{model}: {metrics['correct']}/{metrics['notes']} correct, macro F1 {metrics['macro_f1']:.3f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-model", help="Optional installed local tag, for example llama3.2:1b.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--timeout", type=float, default=90, help="Seconds per local model request.")
    args = parser.parse_args()

    train, test = load_notes(ROOT / "notes.jsonl")
    baseline = TextBaseline(train)
    predictions = {"naive_bayes": [baseline.predict(row["note"]) for row in test]}
    inference = None
    if args.ollama_model:
        try:
            inference = llama_metadata(args.ollama_model, args.timeout)
            model = inference["model"]
            predictions[f"ollama/{model}"] = [
                llama_predict(row["note"], model, args.timeout) for row in test
            ]
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            fallback = args.output / "baseline-only"
            save_results(fallback, train, test, predictions)
            parser.exit(2, f"Local model run incomplete: {error}. Baseline results saved in {fallback}.\n")
    save_results(args.output, train, test, predictions, inference)


if __name__ == "__main__":
    main()
