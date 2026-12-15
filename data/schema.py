from dataclasses import asdict, dataclass


@dataclass
class PromptSample:
    """Represents one labeled prompt in our dataset."""
    id: str
    prompt: str
    source: str            # e.g., "alpaca", "gsm8k", "mbpp"
    difficulty: int        # 0 = Easy, 1 = Hard
    reference_answer: str = ""

    def __post_init__(self) -> None:
        # Runs automatically right after creating a PromptSample
        if not self.prompt.strip():
            raise ValueError("Prompt text cannot be empty.")
        if self.difficulty not in (0, 1):
            raise ValueError("Difficulty must be 0 (Easy) or 1 (Hard).")

    def to_dict(self) -> dict:
        # Converts this object into a plain Python dictionary (for saving as JSON)
        return asdict(self)