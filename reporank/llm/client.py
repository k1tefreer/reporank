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

  支持两种接口格式，用 REPORANK_LLM_API 选择：
    chat       /v1/chat/completions（默认，DeepSeek、通义千问等国内服务商都是这种）
    responses  /v1/responses（OpenAI 的新接口；有些中转站的 codex 渠道只支持这种）
  responses 模式下不传 temperature（推理模型不接受），用流式接收，
  推理强度由 REPORANK_LLM_REASONING 设置（默认 low）

  chat_tools() 支持原生的 Function Calling（W9 Agent 用）。消息用一套与接口无关的
  内部格式，发送前再转成 chat 或 responses 各自的格式：
    {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "arguments"}]}
    {"role": "tool", "tool_call_id": "...", "content": "..."}
  工具定义同样是内部格式 {"name", "description", "parameters"}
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
ENV_API = "REPORANK_LLM_API"
ENV_REASONING = "REPORANK_LLM_REASONING"
API_STYLES = ("chat", "responses")
DEFAULT_REASONING = "low"
DEFAULT_INSTRUCTIONS = "You are a helpful assistant."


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


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON 字符串，由调用方解析：模型可能给出不合法的 JSON


@dataclass
class ToolTurn:
    text: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    completion_tokens: int
    latency: float
    cached: bool


# transport(model, messages, temperature, max_tokens) -> (text, prompt_tokens, completion_tokens)
Transport = Callable[[str, list, float, int], tuple[str, int, int]]
# tool_transport(model, messages, tools, max_tokens) -> (text, [{"id","name","arguments"}], pt, ct[, cached_pt])
ToolTransport = Callable[[str, list, list, int], tuple[str, list[dict], int, int]]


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


def _is_unsupported_endpoint(msg: str) -> bool:
    """中转站对不支持的接口有时返回 404，有时返回 500 + 'not supported'。两种都不该重试。"""
    m = msg.lower()
    return "not supported" in m and ("endpoint" in m or "/v1/" in m)


def _call_guarded(fn, api: str):
    """调用 SDK，把异常统一翻译成 TransientLLMError / LLMConfigError。"""
    import openai

    try:
        return fn()
    except openai.AuthenticationError as e:
        raise LLMConfigError(f"鉴权失败，请检查 {ENV_API_KEY}: {e}") from e
    except (openai.NotFoundError, openai.InternalServerError) as e:
        if isinstance(e, openai.NotFoundError) or _is_unsupported_endpoint(str(e)):
            other = "responses" if api == "chat" else "chat"
            raise LLMConfigError(
                f"该接口不支持 {api} 格式，试试在 .env 里设置 {ENV_API}={other}: {e}") from e
        raise TransientLLMError(f"{type(e).__name__}: {e}") from e
    except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError) as e:
        raise TransientLLMError(f"{type(e).__name__}: {e}") from e
    except openai.BadRequestError as e:
        raise LLMConfigError(f"请求参数被拒绝（模型名或参数不被支持）: {e}") from e


def split_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """chat 格式 -> responses 格式：system 消息合并成 instructions，其余作为 input。"""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    return system or DEFAULT_INSTRUCTIONS, rest


def collect_stream(events) -> tuple[str, int, int]:
    """从 responses 的流式事件里拼出文本和用量。"""
    parts: list[str] = []
    final = None
    for ev in events:
        t = getattr(ev, "type", "")
        if t == "response.output_text.delta":
            parts.append(ev.delta)
        elif t in ("response.completed", "response.incomplete"):
            final = ev.response
        elif t in ("response.failed", "error"):
            r = getattr(ev, "response", None)
            err = getattr(r, "error", None) or getattr(ev, "message", None) or t
            raise TransientLLMError(f"responses 流返回错误: {err}")
    text = "".join(parts)
    u = getattr(final, "usage", None)
    if not text and final is not None:  # 有的实现不发 delta，只在最后给完整输出
        text = getattr(final, "output_text", "") or ""
    return text, (getattr(u, "input_tokens", 0) or 0), (getattr(u, "output_tokens", 0) or 0)


# ---------------------------------------------------------------- Function Calling

def tools_to_chat(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in tools]


def tools_to_responses(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "name": t["name"], "description": t["description"],
             "parameters": t["parameters"]} for t in tools]


def messages_to_chat(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            d = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                d["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]
            out.append(d)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def messages_to_responses(messages: list[dict]) -> tuple[str, list[dict]]:
    """返回 (instructions, input)。

    store=False 时服务端不保存上一轮，历史要整个发回去。function_call 只带
    call_id、name、arguments，不带服务端的 item id：那些 id 没有被保存，带上反而会报错。
    """
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    items: list[dict] = []
    for m in messages:
        r = m["role"]
        if r == "system":
            continue
        if r == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for c in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": c["id"], "name": c["name"],
                              "arguments": c["arguments"]})
        elif r == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        else:
            items.append({"role": r, "content": m["content"]})
    return system or DEFAULT_INSTRUCTIONS, items


def _cached_input(u, details_attr: str) -> int:
    """服务商的前缀缓存命中的输入 token 数（按折扣计费）。没有这项信息时为 0。"""
    d = getattr(u, details_attr, None)
    return (getattr(d, "cached_tokens", 0) or 0) if d is not None else 0


def collect_tool_stream(events) -> tuple[str, list[dict], int, int, int]:
    """从 responses 的流式事件里拼出文本、工具调用和用量。

    返回 (文本, 工具调用, 输入 token, 输出 token, 其中命中服务商缓存的输入 token)。
    """
    parts: list[str] = []
    calls: list[dict] = []
    final = None
    for ev in events:
        t = getattr(ev, "type", "")
        if t == "response.output_text.delta":
            parts.append(ev.delta)
        elif t == "response.output_item.done":
            it = getattr(ev, "item", None)
            if getattr(it, "type", "") == "function_call":
                calls.append({"id": it.call_id, "name": it.name, "arguments": it.arguments or "{}"})
        elif t in ("response.completed", "response.incomplete"):
            final = ev.response
        elif t in ("response.failed", "error"):
            r = getattr(ev, "response", None)
            err = getattr(r, "error", None) or getattr(ev, "message", None) or t
            raise TransientLLMError(f"responses 流返回错误: {err}")
    if final is not None:
        if not calls:  # 有的实现不发 output_item.done，只在最后给完整输出
            for it in getattr(final, "output", None) or []:
                if getattr(it, "type", "") == "function_call":
                    calls.append({"id": it.call_id, "name": it.name, "arguments": it.arguments or "{}"})
        if not parts:
            parts.append(getattr(final, "output_text", "") or "")
    u = getattr(final, "usage", None)
    return ("".join(parts), calls, (getattr(u, "input_tokens", 0) or 0), (getattr(u, "output_tokens", 0) or 0),
            _cached_input(u, "input_tokens_details"))


def _openai_tool_transport(base_url: str, api_key: str, timeout: float,
                           api: str = "chat", reasoning: str | None = DEFAULT_REASONING) -> ToolTransport:
    import openai

    client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def call_chat(model, messages, tools, max_tokens):
        resp = _call_guarded(lambda: client.chat.completions.create(
            model=model, messages=messages_to_chat(messages), tools=tools_to_chat(tools),
            max_tokens=max_tokens,
        ), "chat")
        msg = resp.choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
                 for c in (msg.tool_calls or [])]
        u = resp.usage
        return (msg.content or "", calls, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0),
                _cached_input(u, "prompt_tokens_details"))

    def call_responses(model, messages, tools, max_tokens):
        instructions, inp = messages_to_responses(messages)
        kw = dict(model=model, instructions=instructions, input=inp, tools=tools_to_responses(tools),
                  max_output_tokens=max_tokens, store=False, stream=True)
        if reasoning and reasoning != "default":
            kw["reasoning"] = {"effort": reasoning}
        return _call_guarded(lambda: collect_tool_stream(client.responses.create(**kw)), "responses")

    return call_responses if api == "responses" else call_chat


def _openai_transport(base_url: str, api_key: str, timeout: float,
                      api: str = "chat", reasoning: str | None = DEFAULT_REASONING) -> Transport:
    import openai

    # 关掉 SDK 自带的重试，统一由 LLMClient 重试，便于记录与控制
    client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def call_chat(model, messages, temperature, max_tokens):
        resp = _call_guarded(lambda: client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
        ), "chat")
        text = resp.choices[0].message.content or ""
        u = resp.usage
        return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

    def call_responses(model, messages, temperature, max_tokens):
        instructions, inp = split_messages(messages)
        kw = dict(model=model, instructions=instructions, input=inp,
                  max_output_tokens=max_tokens, store=False, stream=True)
        if reasoning and reasoning != "default":
            kw["reasoning"] = {"effort": reasoning}
        return _call_guarded(lambda: collect_stream(client.responses.create(**kw)), "responses")

    return call_responses if api == "responses" else call_chat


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
        api: str = "chat",
        reasoning: str | None = DEFAULT_REASONING,
        transport: Transport | None = None,
        tool_transport: ToolTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        if api not in API_STYLES:
            raise LLMConfigError(f"{ENV_API} 只能是 {' 或 '.join(API_STYLES)}，收到 {api!r}")
        self.api = api
        self.reasoning = reasoning if api == "responses" else None
        self.max_retries = max_retries
        self.use_cache = use_cache
        self._sleep = sleep
        self._trace: Callable[[dict], None] | None = None
        if transport is None:
            if not api_key:
                raise LLMConfigError(f"缺少 API key：请设置环境变量 {ENV_API_KEY}，或写进仓库根目录的 .env")
            if not base_url:
                raise LLMConfigError(f"缺少接口地址：请设置 {ENV_BASE_URL}，或用 --provider 指定服务商")
            transport = _openai_transport(base_url, api_key, timeout, api, self.reasoning)
            tool_transport = _openai_tool_transport(base_url, api_key, timeout, api, self.reasoning)
        self._transport = transport
        self._tool_transport = tool_transport
        # cached_calls 是本地磁盘缓存命中（不计费）；provider_cached_tokens 是服务商的前缀缓存
        # 命中的输入 token（照常计入 prompt_tokens，但按折扣计费）
        # total_* 把本地缓存命中的调用也算上：比较两种配置的输入规模时要用它，
        # 否则先跑的配置填好的缓存会让后跑的配置看起来更省
        self.usage = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "provider_cached_tokens": 0, "total_prompt_tokens": 0, "total_completion_tokens": 0,
                      "latency_s": 0.0, "retries": 0}

    def __repr__(self) -> str:  # 不打印 key
        return f"LLMClient(model={self.model!r}, base_url={self.base_url!r}, api={self.api!r})"

    @classmethod
    def from_env(cls, *, provider: str | None = None, model: str | None = None, **kw) -> "LLMClient":
        load_dotenv()
        base_url = os.environ.get(ENV_BASE_URL) or (PROVIDERS.get(provider) if provider else None)
        if provider and provider not in PROVIDERS:
            raise LLMConfigError(f"未知服务商 {provider}，可选：{', '.join(PROVIDERS)}")
        model = model or os.environ.get(ENV_MODEL)
        if not model:
            raise LLMConfigError(f"缺少模型名：请用 --model 指定，或设置 {ENV_MODEL}")
        kw.setdefault("api", os.environ.get(ENV_API, "chat").strip().lower() or "chat")
        kw.setdefault("reasoning", os.environ.get(ENV_REASONING, DEFAULT_REASONING).strip().lower())
        return cls(model, base_url=base_url, api_key=os.environ.get(ENV_API_KEY), **kw)

    def set_trace(self, fn: Callable[[dict], None] | None) -> None:
        self._trace = fn

    def _key(self, messages: list, max_tokens: int, tools: list | None = None) -> str:
        d = {"m": self.model, "msg": messages, "t": self.temperature, "mt": max_tokens}
        if tools is not None:
            d["tools"] = tools
        if self.api != "chat":  # chat 模式保持原来的 key，旧缓存仍然有效
            d.update(api=self.api, r=self.reasoning)
        blob = json.dumps(d, ensure_ascii=False, sort_keys=True)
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
                self._count_total(resp.prompt_tokens, resp.completion_tokens)
                self._emit(stage, messages, resp)
                return resp
            except (OSError, ValueError, KeyError):
                pass

        t0 = time.time()
        text, pt, ct = self._retry(
            lambda: self._transport(self.model, messages, self.temperature, max_tokens))

        resp = LLMResponse(text, pt, ct, time.time() - t0, False)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += pt
        self.usage["completion_tokens"] += ct
        self._count_total(pt, ct)
        self.usage["latency_s"] += resp.latency

        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"text": text, "prompt_tokens": pt, "completion_tokens": ct},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        self._emit(stage, messages, resp)
        return resp

    def _count_total(self, pt: int, ct: int) -> None:
        self.usage["total_prompt_tokens"] += pt
        self.usage["total_completion_tokens"] += ct

    def _retry(self, fn):
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except TransientLLMError:
                if attempt == self.max_retries:
                    raise
                self.usage["retries"] += 1
                self._sleep(delay)
                delay *= 2

    def chat_tools(self, messages: list[dict], tools: list[dict], *, stage: str = "",
                   max_tokens: int | None = None) -> ToolTurn:
        """一轮带工具的对话。返回模型的文字和它要调用的工具（可能为空）。"""
        if self._tool_transport is None:
            raise LLMConfigError("这个客户端没有配置工具调用")
        max_tokens = max_tokens or self.max_tokens
        key = self._key(messages, max_tokens, tools)
        path = LLM_CACHE / key[:2] / f"{key}.json"

        if self.use_cache and path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                turn = ToolTurn(d["text"], [ToolCall(**c) for c in d["calls"]],
                                d["prompt_tokens"], d["completion_tokens"], 0.0, True)
                self.usage["cached_calls"] += 1
                self._count_total(turn.prompt_tokens, turn.completion_tokens)
                self._emit_tools(stage, messages, turn)
                return turn
            except (OSError, ValueError, KeyError, TypeError):
                pass

        t0 = time.time()
        out = self._retry(lambda: self._tool_transport(self.model, messages, tools, max_tokens))
        text, calls, pt, ct = out[:4]
        cpt = out[4] if len(out) > 4 else 0
        turn = ToolTurn(text, [ToolCall(c["id"], c["name"], c["arguments"]) for c in calls],
                        pt, ct, time.time() - t0, False)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += pt
        self.usage["completion_tokens"] += ct
        self.usage["provider_cached_tokens"] += cpt
        self._count_total(pt, ct)
        self.usage["latency_s"] += turn.latency

        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"text": text, "calls": calls, "prompt_tokens": pt,
                                       "completion_tokens": ct}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        self._emit_tools(stage, messages, turn)
        return turn

    def _emit_tools(self, stage: str, messages: list, turn: ToolTurn) -> None:
        if self._trace:
            # agent 的历史每一步都在变长，只记最新一条，完整历史由 agent 自己落盘
            self._trace({
                "stage": stage, "model": self.model, "last_message": messages[-1] if messages else None,
                "n_messages": len(messages), "response": turn.text,
                "tool_calls": [c.__dict__ for c in turn.tool_calls],
                "prompt_tokens": turn.prompt_tokens, "completion_tokens": turn.completion_tokens,
                "latency": round(turn.latency, 3), "cached": turn.cached,
            })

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

    def __init__(self, responses: list[str] | None = None, default: str = "",
                 tool_turns: list[dict] | None = None, default_tool_turn: dict | None = None) -> None:
        """tool_turns 的每一项：{"text": "...", "calls": [("工具名", {参数})]}。"""
        self._queue = list(responses or [])
        self._default = default
        self._tool_queue = list(tool_turns or [])
        self._default_tool_turn = default_tool_turn or {"text": "", "calls": []}
        self._n_calls = 0
        self.calls: list[tuple[str, list]] = []
        super().__init__("scripted", transport=self._next, tool_transport=self._next_tools, use_cache=False)

    def _next_tools(self, model, messages, tools, max_tokens):
        t = self._tool_queue.pop(0) if self._tool_queue else self._default_tool_turn
        calls = []
        for name, args in t.get("calls", []):
            self._n_calls += 1
            calls.append({"id": f"call_{self._n_calls}", "name": name,
                          "arguments": args if isinstance(args, str) else json.dumps(args)})
        size = sum(len(str(m.get("content") or "")) for m in messages) // 4
        return t.get("text", ""), calls, size, 10

    def chat_tools(self, messages, tools, *, stage="", max_tokens=None):
        self.calls.append((stage, list(messages)))
        return super().chat_tools(messages, tools, stage=stage, max_tokens=max_tokens)

    def _next(self, model, messages, temperature, max_tokens):
        text = self._queue.pop(0) if self._queue else self._default
        return text, sum(len(m["content"]) for m in messages) // 4, len(text) // 4

    def chat(self, messages, *, stage="", max_tokens=None):
        self.calls.append((stage, messages))
        return super().chat(messages, stage=stage, max_tokens=max_tokens)
