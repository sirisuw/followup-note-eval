# Follow-up Note Evaluation

Can a language model distinguish a confirmed appointment from a request, a cancellation, or a note with no current follow-up status? This evaluation compares a trained text classifier with local Llama 3.2 on fictional appointment notes. All examples are synthetic and describe scheduling documentation.

## Results

Both models scored the **same 24 held-out notes**. The naive Bayes classifier was trained on 32 labeled examples. Llama received a fixed zero-shot prompt that defined the four labels and required a structured JSON response.

| Model | Correct | Accuracy | Macro F1 | Invalid responses |
| --- | ---: | ---: | ---: | ---: |
| Multinomial naive Bayes | **18/24** | **75.0%** | **0.726** | 0 |
| Llama 3.2 1B, local Ollama | 13/24 | 54.2% | 0.553 | 0 |

| Scenario | Notes | Naive Bayes | Llama 3.2 1B |
| --- | ---: | ---: | ---: |
| Paraphrase | 8 | 8/8 | 5/8 |
| Negation | 8 | 5/8 | 7/8 |
| Timeline | 4 | 2/4 | 0/4 |
| Ambiguity | 4 | 3/4 | 1/4 |

Llama got more negation examples right, while the trained baseline scored higher overall. Both produced valid labels on every note. The same setup reproduced all 48 predictions in a second live run.

### What went wrong

- **Latest event matters.** In note-041, an appointment was canceled and subsequently rebooked. Both models returned `canceled` when the reference label was `scheduled`.
- **Confirmation of a different action can mislead.** In note-036, the family confirmed an email address. Llama returned `scheduled` even though there was no booking evidence.
- **Llama handled some explicit negatives correctly.** In note-056, no appointment was requested and the note recorded no booking. Llama correctly returned `unknown`; the baseline returned `requested`.

For a scheduling team, the practical takeaway is to pay particular attention to notes with multiple events and verify the most recent status before acting. The four timeline cases make that error visible, while their small number limits the strength of the comparison.

## How the evaluation works

- **Labels.** `scheduled`, `requested`, `canceled`, and `unknown`. Use the latest documented disposition. A generic suggestion to schedule a visit is unknown unless the note records an active request or booking.
- **Baseline.** A multinomial naive Bayes classifier uses words and bigrams with Laplace smoothing. It learns exclusively from the training split.
- **Llama.** Ollama ran `llama3.2:1b` locally using temperature 0, seed 42, and a JSON schema. The [comparison metrics](comparison-metrics.json) record the Ollama version, model digest, and data hash, as well as confusion matrices and class-level metrics.
- **Audit trail.** [Held-out predictions](heldout-predictions.csv) list each reference label and both predictions. [SQL analysis](error_analysis.sql) joins predictions to the held-out notes and groups errors by scenario.
- **Scope.** The reference labels were created for these 56 synthetic examples. The experiment compares these two model setups on this sample. A broader test with independent labels is needed before using the results in a real scheduling workflow.

## Reproduce

Run the baseline with Python 3.10 or newer. It uses the standard library.

```powershell
python evaluate.py
```

With a local Ollama server running on port 11434, pull the same model tag and run both models.

```powershell
ollama pull llama3.2:1b
python evaluate.py --ollama-model llama3.2:1b --output runs/llama-comparison
```

Open the output folder for `metrics.json` and `predictions.sqlite`. The model tag can change over time; compare its digest with the published metadata when reproducing the result. [Ollama Windows setup](https://docs.ollama.com/windows) · [Llama 3.2 model](https://ollama.com/library/llama3.2) · [Structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Next experiment

Create separate development examples with old and new appointment states, then revise the prompt to distinguish the latest confirmed event from a historical one. Evaluate the revision on a fresh held-out set to see whether timeline accuracy improves without sacrificing negation accuracy.
