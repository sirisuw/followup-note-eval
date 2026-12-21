# Local Llama Experiment

A small experiment with Llama 3.2 1B running locally through Ollama. The task is to identify the latest appointment status in synthetic scheduling notes. A trained naive Bayes classifier provides a baseline for the zero-shot Llama run.

The [dataset](notes.jsonl) contains 56 synthetic scheduling notes. The baseline trains on 32 notes. Both models are evaluated on the same 24 held-out notes using four labels: scheduled, requested, canceled, and unknown.

## Results

| Model | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Naive Bayes | 18/24 | 75.0% | 0.726 |
| Llama 3.2 1B | 13/24 | 54.2% | 0.553 |

| Scenario | Naive Bayes | Llama 3.2 1B |
| --- | ---: | ---: |
| Paraphrase | 8/8 | 5/8 |
| Negation | 5/8 | 7/8 |
| Timeline | 2/4 | 0/4 |
| Ambiguity | 3/4 | 1/4 |

Both models missed a note that described an appointment being canceled and then rebooked. They returned `canceled` instead of `scheduled`. Llama correctly handled more negation cases, and the baseline scored higher overall. Two reruns reproduced all 48 published predictions. With only four timeline examples, the next experiment should expand that group in a fresh test set.

[Held-out predictions](heldout-predictions.csv) · [Comparison metrics and model settings](comparison-metrics.json) · [SQL error analysis](error_analysis.sql)

## Reproduce

Run the baseline with Python 3.10 or later. It uses the standard library.

```sh
python evaluate.py
```

To run both models, start Ollama locally, then run:

```sh
ollama pull llama3.2:1b
python evaluate.py --ollama-model llama3.2:1b --output runs/llama-comparison
```

Each run writes `metrics.json` and `predictions.sqlite`. Use the saved dataset fingerprint and model digest to check that a rerun uses the same inputs. If Ollama is unavailable, the evaluator saves the baseline in a separate `baseline-only` folder and exits with an error.
