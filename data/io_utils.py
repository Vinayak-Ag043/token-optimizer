import json
from pathlib import Path
from data.schema import PromptSample


def save_samples(samples: list[PromptSample], filepath: str) -> None:
    """Saves a list of PromptSample objects to a JSONL file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_samples(filepath: str) -> list[PromptSample]:
    """Loads PromptSample objects from a JSONL file."""
    path = Path(filepath)
    samples: list[PromptSample] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                samples.append(PromptSample(**record))

    return samples
