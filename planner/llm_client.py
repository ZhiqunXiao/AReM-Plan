"""LLM client wrapper using OpenAI-compatible API."""
from __future__ import annotations
import json
import os
import re
import time
import httpx
from openai import OpenAI

# The local shell exports ALL_PROXY as socks://..., which httpx/OpenAI client
# does not accept. Remove it so the HTTP proxy settings can be used instead.
os.environ.pop("ALL_PROXY", None)
os.environ.pop("all_proxy", None)

_TOKENIZER = None
_TOKENIZER_SOURCE = ""


def _normalize_openai_base_url(raw_base_url: str) -> str:
    if not raw_base_url:
        return "https://api.openai.com/v1"
    normalized = raw_base_url.rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized

def get_client() -> OpenAI:
    base = _normalize_openai_base_url(os.environ.get("OPENAI_API_BASE_URL", "https://api.openai.com/v1"))
    kwargs = {
        "api_key": os.environ.get("OPENAI_API_KEY", ""),
        "base_url": base,
        "timeout": float(os.environ.get("OPENAI_TIMEOUT", "30")),
    }
    if os.environ.get("OPENAI_TRUST_ENV", "true").strip().lower() in {"0", "false", "no"}:
        kwargs["http_client"] = httpx.Client(trust_env=False)
    return OpenAI(**kwargs)


def _extra_body_for_model(model: str) -> dict | None:
    if os.environ.get("DEEPSEEK_THINKING_DISABLED", "").strip().lower() not in {"1", "true", "yes"}:
        return None
    base = os.environ.get("OPENAI_API_BASE_URL", "")
    if "deepseek" not in base.lower() and "deepseek" not in model.lower():
        return None
    return {"thinking": {"type": "disabled"}}


def _context_log_path() -> str:
    return os.environ.get("HEUSYM_LLM_CONTEXT_LOG") or os.environ.get("LLM_CONTEXT_LOG", "")


def _load_tokenizer():
    global _TOKENIZER, _TOKENIZER_SOURCE
    tokenizer_path = os.environ.get("TOKENIZER_PATH") or os.environ.get("LOCAL_MODEL_PATH") or ""
    if not tokenizer_path:
        return None, "char_estimate"
    if _TOKENIZER is not None and _TOKENIZER_SOURCE == tokenizer_path:
        return _TOKENIZER, tokenizer_path
    try:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        _TOKENIZER_SOURCE = tokenizer_path
        return _TOKENIZER, tokenizer_path
    except Exception:
        _TOKENIZER = None
        _TOKENIZER_SOURCE = ""
        return None, "char_estimate"


def _estimate_prompt_tokens(messages: list[dict]) -> tuple[int, str]:
    tokenizer, source = _load_tokenizer()
    if tokenizer is not None:
        try:
            token_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            return len(token_ids), source
        except Exception:
            pass
        try:
            text = "\n".join(f"{item.get('role', 'user')}: {item.get('content', '')}" for item in messages)
            return len(tokenizer.encode(text, add_special_tokens=True)), source
        except Exception:
            pass
    text = "\n".join(f"{item.get('role', 'user')}: {item.get('content', '')}" for item in messages)
    return max(0, (len(text) + 3) // 4), "char_estimate"


def _exception_details(exc: Exception) -> dict:
    details = {
        "type": exc.__class__.__name__,
        "message": str(exc),
        "repr": repr(exc),
    }
    for attr in ("status_code", "code", "type", "body"):
        value = getattr(exc, attr, None)
        if value is not None:
            details[attr] = str(value)
    response = getattr(exc, "response", None)
    if response is not None:
        details["response"] = str(response)
        text = getattr(response, "text", None)
        if text:
            details["response_text"] = str(text)
    return details


def _parse_context_error(text: str) -> dict | None:
    pattern = re.compile(
        r"maximum context length is (?P<context>\d+) tokens.*?"
        r"requested (?P<output>\d+) output tokens.*?"
        r"prompt contains at least (?P<input>\d+) input tokens.*?"
        r"total of at least (?P<total>\d+) tokens",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(text)
    if match:
        return {key: int(value) for key, value in match.groupdict().items()}
    lowered = text.lower()
    if any(marker in lowered for marker in ("maximum context length", "context length", "input_tokens", "prompt contains")):
        return {"detected": True}
    return None


def _context_metadata() -> dict:
    keys = {
        "method": "HEUSYM_CONTEXT_METHOD",
        "baseline": "HEUSYM_CONTEXT_BASELINE",
        "case_id": "HEUSYM_CONTEXT_CASE_ID",
        "scene_id": "HEUSYM_CONTEXT_SCENE_ID",
        "task_type": "HEUSYM_CONTEXT_TASK_TYPE",
        "checkpoint_path": "HEUSYM_CONTEXT_CHECKPOINT",
    }
    return {name: os.environ.get(env_key, "") for name, env_key in keys.items()}


def _write_context_event(
    *,
    status: str,
    messages: list[dict],
    model: str,
    kwargs: dict,
    exception: Exception | None = None,
) -> None:
    path = _context_log_path()
    if not path:
        return
    prompt_tokens, token_source = _estimate_prompt_tokens(messages)
    output_budget = int(kwargs.get("max_tokens") or os.environ.get("OPENAI_MAX_TOKENS") or 0)
    context_window = int(os.environ.get("CONTEXT_WINDOW", "0") or 0)
    total_requested = prompt_tokens + output_budget if output_budget else prompt_tokens
    exc_details = _exception_details(exception) if exception else None
    exc_text = json.dumps(exc_details, ensure_ascii=False) if exc_details else ""
    parsed_context_error = _parse_context_error(exc_text) if exc_text else None
    event = {
        "time": time.time(),
        "status": status,
        "model": model,
        "max_tokens": output_budget,
        "context_window": context_window,
        "prompt_tokens_estimated": prompt_tokens,
        "token_source": token_source,
        "total_tokens_estimated": total_requested,
        "preflight_context_overflow": bool(context_window and output_budget and total_requested > context_window),
        "parsed_context_error": parsed_context_error,
        "is_context_overflow": bool(parsed_context_error)
        or bool(context_window and output_budget and total_requested > context_window and token_source != "char_estimate"),
        "context": _context_metadata(),
        "exception": exc_details,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def _extract_content(resp) -> str:
    if isinstance(resp, str):
        return resp

    try:
        content = resp.choices[0].message.content
        if content is not None:
            return content
    except Exception:
        pass

    try:
        content = resp["choices"][0]["message"]["content"]
        if content is not None:
            return content
    except Exception:
        pass

    if hasattr(resp, "content"):
        content = getattr(resp, "content")
        if content is not None:
            return content

    if isinstance(resp, dict):
        for key in ("content", "text"):
            if key in resp and resp[key] is not None:
                return resp[key]

    return ""


def _collect_stream_content(client: OpenAI, messages: list[dict], model: str, temperature: float, **kwargs) -> str:
    extra_body = _extra_body_for_model(model)
    if extra_body and "extra_body" not in kwargs:
        kwargs["extra_body"] = extra_body
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
        **kwargs,
    )
    pieces: list[str] = []
    for chunk in stream:
        try:
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                pieces.append(piece)
                continue
        except Exception:
            pass
        try:
            piece = chunk["choices"][0]["delta"].get("content")
            if piece:
                pieces.append(piece)
        except Exception:
            pass
    return "".join(pieces)


def chat(messages: list[dict], model: str = "gpt-4o", temperature: float = 0.7, **kwargs) -> str:
    client = get_client()
    if "max_tokens" not in kwargs and os.environ.get("OPENAI_MAX_TOKENS"):
        kwargs["max_tokens"] = int(os.environ["OPENAI_MAX_TOKENS"])
    extra_body = _extra_body_for_model(model)
    if extra_body and "extra_body" not in kwargs:
        kwargs["extra_body"] = extra_body
    request_kwargs = {**kwargs, "temperature": temperature}
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, **kwargs
        )
    except Exception as exc:
        _write_context_event(
            status="error",
            messages=messages,
            model=model,
            kwargs=request_kwargs,
            exception=exc,
        )
        raise
    _write_context_event(status="ok", messages=messages, model=model, kwargs=request_kwargs)
    content = _extract_content(resp)
    if content and not content.lstrip().startswith("data:"):
        return content

    # Some OpenAI-compatible gateways return empty or SSE-style content unless
    # the request is made in streaming mode. Retry once and collect the stream.
    retry_kwargs = dict(kwargs)
    retry_kwargs.pop("stream", None)
    retry_kwargs.pop("response_format", None)
    try:
        content = _collect_stream_content(client, messages, model, temperature, **retry_kwargs)
    except Exception:
        content = ""

    if content:
        return content

    if isinstance(resp, str):
        return resp
    if isinstance(content, str):
        return content

    raise TypeError(f"Unrecognized response type from LLM client: {type(resp)!r}")


def chat_json(messages: list[dict], model: str = "gpt-4o", temperature: float = 0.2) -> dict | list:
    content = chat(
        messages,
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        max_tokens=int(os.environ.get("OPENAI_JSON_MAX_TOKENS", os.environ.get("OPENAI_MAX_TOKENS", "2048"))),
    )
    return _loads_json_content(content)


def _loads_json_content(content: str) -> dict | list:
    """Parse JSON from OpenAI-compatible gateways that may wrap JSON text."""

    text = (content or "").strip()
    if not text:
        raise json.JSONDecodeError("Empty JSON response from LLM", content or "", 0)

    parse_error: json.JSONDecodeError | None = None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        parse_error = exc

    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
            return parsed
        except json.JSONDecodeError:
            continue

    prefix = text[:240].replace("\n", "\\n")
    suffix = text[-240:].replace("\n", "\\n")
    message = f"Could not parse JSON from LLM response. prefix={prefix!r} suffix={suffix!r}"
    raise json.JSONDecodeError(message, text, 0) from parse_error
