from data.io_utils import load_samples, save_samples
from data.schema import PromptSample


def test_save_and_load_roundtrip(tmp_path):
    samples = [
        PromptSample(id="e1", prompt="Capital of India?", source="qa", difficulty=0),
        PromptSample(id="h1", prompt="Prove sqrt(2) is irrational.", source="math", difficulty=1),
    ]
    out_file = tmp_path / "sample.jsonl"

    save_samples(samples, str(out_file))
    loaded = load_samples(str(out_file))

    assert len(loaded) == 2
    assert loaded[1].difficulty == 1
    assert loaded[0].prompt == "Capital of India?"
