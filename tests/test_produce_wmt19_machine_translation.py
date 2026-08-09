from __future__ import annotations

import importlib
import sys
from pathlib import Path

from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

sys.path.insert(0, str(Path(__file__).parents[1]))
_script = importlib.import_module("scripts.produce_wmt19_machine_translation")
QwenPromptCost = _script.QwenPromptCost
_path_component = _script._path_component


class _Tokenizer:
    def apply_chat_template(self, messages, **_options):
        return "\n".join(message["content"] for message in messages)

    def __call__(self, prompt, *, add_special_tokens):
        assert add_special_tokens is True
        return {"input_ids": prompt.split()}


def test_qwen_prompt_cost_includes_generation_budget() -> None:
    cost = QwenPromptCost(
        source_role=Role.SOURCE,
        source_language=Lang.ZH,
        target_language=Lang.EN,
        model="unused",
        revision="unused",
        cache_dir=None,
        local_files_only=True,
        max_new_tokens=32,
    )
    cost._tokenizer = _Tokenizer()
    sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: "one short sentence"},
            meta={TextMeta.LANG: Lang.ZH},
        )
    }

    value = cost(sample)

    assert value > 32


def test_qwen_prompt_cost_reads_lightweight_wmt19_row() -> None:
    cost = QwenPromptCost(
        source_role=Role.TARGET,
        source_language=Lang.EN,
        target_language=Lang.ZH,
        model="unused",
        revision="unused",
        cache_dir=None,
        local_files_only=True,
        max_new_tokens=32,
    )
    cost._tokenizer = _Tokenizer()

    value = cost({"translation": {"zh": "unused", "en": "source sentence"}})

    assert value > 32


def test_path_component_normalizes_hugging_face_slice() -> None:
    assert _path_component("train[:16]") == "train--16"
