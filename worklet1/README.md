# PRISM Perception Block

PRISM collects Android and wearable signals, validates event batches, aggregates sensor windows, and produces conservative semantic summaries for downstream PRISM components.

## Current components

- `android/`: Android collectors, privacy filtering, local storage, and encrypted hub upload.
- `src/prism_sensor/`: ingest validation, buffering, window processing, persistence, TLS server, and API.
- `src/perception_engine/interpreters/android/`: deterministic specialist interpreters and semantic reasoning.
- `schemas/`: event and perception JSON contracts.

The semantic response contract is [prism_semantic_interpretation.schema.json](schemas/prism_semantic_interpretation.schema.json).

The hub summarises each 30-second window in one of two ways, chosen with `--reasoning`:

- **`light` (default):** the rule-based interpreters decide the facts, the category and the confidence. A small Ollama model (`qwen2.5:1.5b`) only joins them into one sentence, and only when the situation is new. A sentence that adds, changes or drops a fact is replaced by one written by the rules. Emotion and behaviour patterns are left empty. Runs on a laptop without a graphics card.
- **`full`:** a large model (`qwen3.5:9b`) writes the whole interpretation. Ollama's published Qwen 3.5 tags currently include 0.8B, 2B, 4B, 9B, 27B, 35B, and 122B; there is no `qwen3.5:7b` tag.

Install Ollama and pull the model you need:

```sh
ollama pull qwen2.5:1.5b
```

The hub can use a different model through `--llm-model`, or none with `--no-llm`: the summaries are then written by the rules alone.

### Suggestions

The hub adds suggestions to each window for the phone's Suggestions card. They are fixed rules in [suggestions.py](src/prism_sensor/suggestions.py), not written by the model: return a missed call from a saved contact, someone called three times, look up while walking with the screen on, and take a break after 15 of 20 minutes in social or entertainment apps. Windows older than `--llm-max-lag-seconds` get none.

## Python package layout

The existing `src/prism_sensor/` modules cover the server, pipeline, window processor, models, buffer, and store responsibilities. Install them and their runtime dependencies with the root `pyproject.toml`.

## Development

Python sources are under `src/`. Install the Python package and test tools, run the pipeline integration check, then start the hub:

```sh
python -m pip install -e '.[test]'
pytest
prism-hub --no-mdns
```

The hub advertises `_prism-hub._tcp` for Android discovery. Pass `--no-mdns` to disable LAN advertisement. The Android application is under `android/`; see [android/README.md](android/README.md) for its build and runtime notes.
