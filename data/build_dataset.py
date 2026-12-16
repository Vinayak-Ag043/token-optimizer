from datasets import load_dataset

from data.io_utils import save_samples
from data.schema import PromptSample

OUTPUT_PATH = "data/raw_prompts.jsonl"


def fetch_easy_samples(limit: int = 150) -> list[PromptSample]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    samples: list[PromptSample] = []

    for idx, row in enumerate(ds):
        instruction = row["instruction"].strip()
        extra_input = row["input"].strip()
        output = row["output"].strip()

        # Keep only short, standalone prompts for the Easy bucket
        if extra_input != "" or len(instruction) > 120 or not output:
            continue

        samples.append(
            PromptSample(
                id=f"alpaca_{idx}",
                prompt=instruction,
                source="alpaca",
                difficulty=0,
                reference_answer=output,
            )
        )
        if len(samples) >= limit:
            break

    return samples


def fetch_hard_math_samples(limit: int = 75) -> list[PromptSample]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    samples: list[PromptSample] = []

    for idx, row in enumerate(ds.select(range(limit))):
        samples.append(
            PromptSample(
                id=f"gsm8k_{idx}",
                prompt=row["question"].strip(),
                source="gsm8k",
                difficulty=1,
                reference_answer=row["answer"].strip(),
            )
        )

    return samples


def fetch_hard_code_samples(limit: int = 75) -> list[PromptSample]:
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    samples: list[PromptSample] = []

    for idx, row in enumerate(ds.select(range(limit))):
        samples.append(
            PromptSample(
                id=f"mbpp_{idx}",
                prompt=row["text"].strip(),
                source="mbpp",
                difficulty=1,
                reference_answer=row["code"].strip(),
            )
        )

    return samples


def main() -> None:
    easy = fetch_easy_samples(150)
    math_hard = fetch_hard_math_samples(75)
    code_hard = fetch_hard_code_samples(75)

    all_samples = easy + math_hard + code_hard
    save_samples(all_samples, OUTPUT_PATH)

    print(f"Saved {len(all_samples)} samples to {OUTPUT_PATH}")
    print(f"Easy: {len(easy)} | Math Hard: {len(math_hard)} | Code Hard: {len(code_hard)}")


if __name__ == "__main__":
    main()
