# Plant Fault Agent

Fault diagnosis for a simulated manufacturing line (cut, process, inspect) using a small language model. It compares hand-written rules, a base model, the base model given a maintenance manual, and a LoRA fine-tuned model.

All data is synthetic. The plant, faults and readings are invented.

## Results

Model: Qwen2.5-1.5B-Instruct on a Colab T4. 300 test cases per set, 50 per fault.

### Hard test set

Each signal is hidden with 50% probability, and each case has a short operator note. Test notes use different phrasing from training notes.

| Method | Accuracy | Invalid answers | Sec/case |
|---|---|---|---|
| Rules | 47.0% | 137/300 | <0.001 |
| Base model | 45.0% | 5/300 | 0.346 |
| Base + manual | 70.0% | 0/300 | 0.523 |
| **LoRA fine-tuned + manual** | **83.3%** | **0/300** | 0.184 |

Latency is not a fair comparison: the fine-tuned model was saved in 16-bit, while the base model was loaded with default settings.

| Fault | Fine-tuned correct |
|---|---|
| conveyor_jam | 50/50 |
| communication_error | 50/50 |
| sensor_fault | 45/50 |
| bcr_read_failure | 39/50 |
| photoeye_dirty | 34/50 |
| vfd_fault | 32/50 |

### Easy test set

All signals present, no notes.

| Method | Accuracy | Invalid answers | Sec/case |
|---|---|---|---|
| Rules | 100% | 0/300 | <0.001 |
| Base model | 33.3% | 50/300 | 0.331 |

The rules mirror how this data is generated, which is why the hard set exists.

## What I learned

- **Top-3 retrieval missed key manual sections.** On an earlier version of the hard set, it never retrieved the barcode reader section. With only six short sections, the model now gets the whole manual.
- **Missing values leaked the label.** The first hard set hid different signals for each fault, so a model could guess from what was missing. Signals are now hidden at random.

## Limitations

- The notes are hand-written, with only two training and two test phrases per fault (12 test phrases in total).
- The manual was written by someone who had seen the test notes, and some wording overlaps. This may inflate the scores that use it.
- The choice to supply the whole manual was made after looking at test results. There is no separate validation set.
- Results come from a single training run.

## Run it

```bash
pip install -r requirements.txt
python sim/injector.py                              # data/train.jsonl, data/test.jsonl
python sim/harden.py                                # data/*_hard.jsonl
python eval/score.py rules data/test_hard.jsonl
python eval/score.py llm data/test_hard.jsonl       # GPU recommended
python eval/score.py rag data/test_hard.jsonl       # base + manual
python eval/train_lora.py                           # needs a GPU
python eval/score.py ft data/test_hard.jsonl
```

## Layout

| Path | Contents |
|---|---|
| `sim/` | Plant simulator, fault injector, hard set builder |
| `data/` | Fault definitions and generated cases |
| `manual/` | Maintenance manual |
| `eval/` | Scoring, manual lookup, LoRA training |

## Next

An agent that starts from the operator note and chooses which signals to check before diagnosing.
