import pytest
from data.schema import PromptSample


def test_valid_prompt_sample():
    sample = PromptSample(id="1", prompt="What is 2+2?", source="alpaca", difficulty=0)
    assert sample.difficulty == 0
    assert sample.to_dict()["id"] == "1"


def test_invalid_difficulty_raises():
    with pytest.raises(ValueError):
        PromptSample(id="2", prompt="Explain quantum mechanics", source="test", difficulty=5)