import json

import pytest
from PIL import Image

from vlm_finetune.data import (
    Example,
    ImageTextDataset,
    find_data_problems,
    open_rgb_image,
    read_jsonl,
)
from vlm_finetune.settings import SAMPLE_EVAL_FILE, SAMPLE_IMAGE_DIR, SAMPLE_TRAIN_FILE

RECORD = {"image": "a.jpg", "question": " What is it? ", "answer": " A coat. "}


def write_lines(path, *lines):
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_reads_records_trims_text_and_skips_blank_lines(tmp_path):
    dataset = write_lines(tmp_path / "d.jsonl", json.dumps(RECORD), "", "  ")

    assert read_jsonl(dataset, tmp_path) == [
        Example(tmp_path / "a.jpg", "What is it?", "A coat.")
    ]


@pytest.mark.parametrize(
    "line, message",
    [
        ("{not json", "d.jsonl:2 is not valid JSON"),
        ('["a list"]', "d.jsonl:2 must contain a JSON object"),
        ('{"image": "a.jpg"}', "d.jsonl:2 is missing: answer, question"),
        (json.dumps({**RECORD, "answer": 3}), "d.jsonl:2 must use text for: answer"),
    ],
)
def test_bad_records_name_the_line(tmp_path, line, message):
    dataset = write_lines(tmp_path / "d.jsonl", json.dumps(RECORD), line)

    with pytest.raises(ValueError, match=message):
        read_jsonl(dataset, tmp_path)


def test_empty_dataset_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="has no examples"):
        read_jsonl(write_lines(tmp_path / "d.jsonl", ""), tmp_path)


def test_problems_are_collected_for_every_row(tmp_path):
    problems = find_data_problems(
        [Example(tmp_path / "gone.jpg", "", "ok"), Example(tmp_path, "ok", "")]
    )

    assert len(problems) == 4
    assert problems[0].startswith("Row 1: image not found")
    assert problems[-1] == "Row 2: answer is empty"


def test_images_are_converted_to_rgb(tmp_path):
    Image.new("RGBA", (4, 4)).save(tmp_path / "alpha.png")

    assert open_rgb_image(tmp_path / "alpha.png").mode == "RGB"


def test_bundled_samples_are_valid_and_do_not_overlap():
    train = read_jsonl(SAMPLE_TRAIN_FILE, SAMPLE_IMAGE_DIR)
    held_out = read_jsonl(SAMPLE_EVAL_FILE, SAMPLE_IMAGE_DIR)

    assert find_data_problems([*train, *held_out]) == []
    assert not {row.image for row in train} & {row.image for row in held_out}
    assert ImageTextDataset(train)[0] == train[0]
