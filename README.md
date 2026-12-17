# Can Qwen extract the right JSON?

A JSON parser will happily accept `{"city": "Boston"}` when the text says Brooklyn. I wanted to see how often a small model gets the format right while missing the content.

In my first ten examples, all ten responses parsed after I stripped Markdown fences. None matched the reference object exactly. That small run is a starting point for inspecting mistakes. The repository contains the pretrained baseline. Training a LoRA adapter is still open.

## Run the baseline

Use Python and a recent release of PyTorch and Hugging Face Transformers. The first run downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and the [JSON extraction dataset](https://huggingface.co/datasets/robdixon/json-extraction). The model uses Apple’s Metal backend when available and falls back to the CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch transformers datasets
python src/audit_dataset.py
python src/evaluate_baseline.py
```

The [audit](src/audit_dataset.py) checks for invalid target JSON, blank inputs and repeated instruction–text pairs within each split. The [evaluator](src/evaluate_baseline.py) shuffles the validation split with seed 42 and takes ten examples. It reports how many raw responses parse, how many parse after cleanup and how many match the reference.

The last check compares the parsed Python objects. Reordering keys is fine. A missing field or a differently ordered list can still fail the whole example.
