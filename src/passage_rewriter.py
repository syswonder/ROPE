import json
import os
import re
from pathlib import Path

import httpx
from openai import OpenAI

from src.run_metrics import token_usage_from_response


REWRITE_NONE = "none"
DEFAULT_REWRITE_LLM_MODEL = "gpt-4o-mini"


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def append_jsonl(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text):
    return THINK_BLOCK_RE.sub("", text).strip()


class OpenAIChatLLM:
    def __init__(self, model_name, enable_thinking=None):
        http_client = httpx.Client(timeout=60.0, trust_env=True)
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            http_client=http_client,
        )
        self.model_name = model_name
        self.enable_thinking = enable_thinking

    def infer_with_token_usage(self, messages):
        kwargs = {}
        if self.enable_thinking:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}
            }
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0,
            max_tokens=2000,
            **kwargs,
        )
        return (
            strip_think_blocks(response.choices[0].message.content),
            token_usage_from_response(response),
        )

    def infer(self, messages):
        text, _usage = self.infer_with_token_usage(messages)
        return text
