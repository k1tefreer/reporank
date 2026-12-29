"""LLM 客户端：OpenAI 兼容接口 + 重试 + 缓存 + 用量记录。

兼容所有 OpenAI 格式的接口（DeepSeek、通义千问 DashScope 兼容模式、硅基流动等），
由 base_url 和 model 决定用哪家。

几个工程上的决定：

  API key 只从环境变量或 .env 读取，不接受命令行参数，也不会出现在
  repr 或任何结果文件里。key 一旦进了 git 历史就等于泄露

  可重试的错误（网络、超时、限流、5xx）按指数退避重试；鉴权失败、
  参数错误这类重试也没用的错误直接抛出

  响应按 (模型, 消息, 温度, max_tokens) 缓存到磁盘。即使温度为 0，
  服务商的输出也不完全确定；有缓存，重跑实验的结果才可复现，也不重复花钱

  每次调用记录 token 数与耗时，命中缓存的调用单独计数（不计费）
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CACHE_DIR = Path(os.environ.get("REPORANK_CACHE", Path.home() / ".cache" / "reporank"))
LLM_CACHE = CACHE_DIR / "llm"

# 常见服务商的 OpenAI 兼容地址。模型名各家不同、会更新，以控制台为准，所以这里不写死
PROVIDERS = {
    "deepseek": "https://api.deepseek.com",
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "siliconflow": "https://api.siliconflow.cn/v1",
}

ENV_BASE_URL = "REPORANK_LLM_BASE_URL"
ENV_API_KEY = "REPORANK_LLM_API_KEY"
ENV_MODEL = "REPORANK_LLM_MODEL"


class TransientLLMError(Exception):
    """可重试的错误：网络、超时、限流、服务端 5xx。"""


class LLMConfigError(Exception):
    """配置缺失或错误，重试无用。"""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency: float
    cached: bool


# transport(model, messages, temperature, max_tokens) -> (text, prompt_tokens, completion_tokens)
Transport = Callable[[str, list, float, int], tuple[str, int, int]]


def load_dotenv(path: str | Path = ".env") -> None:
    """读取 KEY=VALUE 格式的 .env，不覆盖已有的环境变量。不引入额外依赖。"""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _openai_transport(base_url: str, api_key: str, timeout: float) -> Transport:
    import openai

    # 关掉 SDK 自带的重试，统一由 LLMClient 重试，便于记录与控制
    client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    transient = (openai.APIConnectionError, openai.APITimeoutError,
                 openai.RateLimitError, openai.InternalServerError)

    def call(model, messages, temperature, max_tokens):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
            )
        except transient as e:
            raise TransientLLMError(f"{type(e).__name__}: {e}") from e
        except openai.AuthenticationError as e:
            raise LLMConfigError(f"鉴权失败，请检查 {ENV_API_KEY}: {e}") from e
        text = resp.choices[0].message.content or ""
        u = resp.usage
        return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

    return call


class LLMClient:
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        max_retries: int = 4,
        use_cache: bool = True,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.use_cache = use_cache
        self._sleep = sleep
        self._trace: Callable[[dict], None] | None = None
        if transport is None:
            if not api_key:
                raise LLMConfigError(f"缺少 API key：请设置环境变量 {ENV_API_KEY}，或写进仓库根目录的 .env")
            if not base_url:
                raise LLMConfigError(f"缺少接口地址：请设置 {ENV_BASE_URL}，或用 --provider 指定服务商")
            transport = _openai_transport(base_url, api_key, timeout)
        self._transport = transport
        self.usage = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "latency_s": 0.0, "retries": 0}

    def __repr__(self) -> str:  # 不打印 key
        return f"LLMClient(model={self.model!r}, base_url={self.base_url!r})"

    @classmethod
    def from_env(cls, *, provider: str | None = None, model: str | None = None, **kw) -> "LLMClient":
        load_dotenv()
        base_url = os.environ.get(ENV_BASE_URL) or (PROVIDERS.get(provider) if provider else None)
        if provider and provider not in PROVIDERS:
            raise LLMConfigError(f"未知服务商 {provider}，可选：{', '.join(PROVIDERS)}")
        model = model or os.environ.get(ENV_MODEL)
        if not model:
            raise LLMConfigError(f"缺少模型名：请用 --model 指定，或设置 {ENV_MODEL}")
        return cls(model, base_url=base_url, api_key=os.environ.get(ENV_API_KEY), **kw)

    def set_trace(self, fn: Callable[[dict], None] | None) -> None:
        self._trace = fn

    def _key(self, messages: list, max_tokens: int) -> str:
        blob = json.dumps({"m": self.model, "msg": messages, "t": self.temperature, "mt": max_tokens},
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], *, stage: str = "", max_tokens: int | None = None) -> LLMResponse:
        max_tokens = max_tokens or self.max_tokens
        key = self._key(messages, max_tokens)
        path = LLM_CACHE / key[:2] / f"{key}.json"

        if self.use_cache and path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                resp = LLMResponse(d["text"], d["prompt_tokens"], d["completion_tokens"], 0.0, True)
                self.usage["cached_calls"] += 1
                self._emit(stage, messages, resp)
                return resp
            except (OSError, ValueError, KeyError):
                pass

        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                text, pt, ct = self._transport(self.model, messages, self.temperature, max_tokens)
                break
            except TransientLLMError:
                if attempt == self.max_retries:
                    raise
                self.usage["retries"] += 1
                self._sleep(delay)
                delay *= 2

        resp = LLMResponse(text, pt, ct, time.time() - t0, False)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += pt
        self.usage["completion_tokens"] += ct
        self.usage["latency_s"] += resp.latency

        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"text": text, "prompt_tokens": pt, "completion_tokens": ct},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        self._emit(stage, messages, resp)
        return resp

    def _emit(self, stage: str, messages: list, resp: LLMResponse) -> None:
        if self._trace:
            self._trace({
                "stage": stage, "model": self.model, "messages": messages, "response": resp.text,
                "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
                "latency": round(resp.latency, 3), "cached": resp.cached,
            })


class ScriptedLLM(LLMClient):
    """按顺序返回预设回答的假 LLM，用于测试和 --llm dry-run。

    回答用完之后返回 default。每次调用的 stage 与 messages 记在 calls 里，
    便于测试检查流水线发出了什么请求。
    """

    def __init__(self, responses: list[str] | None = None, default: str = "") -> None:
        self._queue = list(responses or [])
        self._default = default
        self.calls: list[tuple[str, list]] = []
        super().__init__("scripted", transport=self._next, use_cache=False)

    def _next(self, model, messages, temperature, max_tokens):
        text = self._queue.pop(0) if self._queue else self._default
        return text, sum(len(m["content"]) for m in messages) // 4, len(text) // 4

    def chat(self, messages, *, stage="", max_tokens=None):
        self.calls.append((stage, messages))
        return super().chat(messages, stage=stage, max_tokens=max_tokens)
