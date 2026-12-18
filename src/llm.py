"""Vendor-agnostic vision LLM call via LiteLLM.

The model is picked by name using LiteLLM's provider prefixes, e.g.
"gpt-4o", "anthropic/claude-sonnet-4-5", "gemini/gemini-2.5-pro",
"mistral/pixtral-large-latest", "ollama/qwen2.5vl". API keys are read from
the environment: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, ...
"""

import base64
import json
import re

import litellm
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _image_part(image) -> dict:
    """JPEG bytes (or a ready data:/http URL string) -> OpenAI-style image content part."""
    if isinstance(image, (bytes, bytearray)):
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
    else:
        url = str(image)
    return {"type": "image_url", "image_url": {"url": url}}


def parse_json(text: str) -> dict:
    """Extract a JSON object from the model's reply (handles ```json fences and extra text)."""
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def _usage(response) -> dict:
    """Token counts and cost (USD) of a litellm response; cost is None if the model has no known price."""
    u = getattr(response, "usage", None)
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:
        cost = None
    return {
        "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
        "total_tokens": getattr(u, "total_tokens", 0) or 0,
        "cost": cost,
    }


def _reasoning(response) -> str | None:
    """Extract the reasoning trace from a litellm response, if the provider returned one."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    msg = getattr(choices[0], "message", None)
    if msg is None:
        return None
    rc = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if isinstance(rc, str) and rc:
        return rc
    blocks = getattr(msg, "thinking_blocks", None)
    if blocks:
        parts = []
        for b in blocks:
            text = b.get("thinking") if isinstance(b, dict) else getattr(b, "thinking", None)
            if text:
                parts.append(text)
        if parts:
            return "\n\n".join(parts)
    items = getattr(msg, "reasoning_items", None)
    if items:
        return json.dumps(items, ensure_ascii=False, default=str)
    psf = getattr(msg, "provider_specific_fields", None)
    if isinstance(psf, dict):
        rc = psf.get("reasoning_content") or psf.get("reasoning")
        if isinstance(rc, str) and rc:
            return rc
    return None


def call_llm(prompt: str, images: list, model: str, **kwargs) -> tuple:
    """Send the prompt and page images to `model`.

    Returns (contract dict, usage dict with prompt/completion/total tokens and cost, reasoning trace or None).
    If the reply is not valid JSON, the call was still paid for: the raised error carries
    the usage as `e.usage` and any reasoning trace as `e.reasoning`.
    Extra kwargs (temperature, max_tokens, api_base, timeout, ...) go straight to litellm.completion.
    """
    content = [{"type": "text", "text": prompt}] + [_image_part(img) for img in images]
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": content}],
        **kwargs,
    )
    usage = _usage(response)
    reasoning = _reasoning(response)
    try:
        return parse_json(response.choices[0].message.content or ""), usage, reasoning
    except Exception as e:
        e.usage = usage
        e.reasoning = reasoning
        raise
