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


def call_llm(prompt: str, images: list, model: str, **kwargs) -> tuple:
    """Send the prompt and page images to `model`.

    Returns (contract dict, usage dict with prompt/completion/total tokens and cost).
    If the reply is not valid JSON, the call was still paid for: the raised error carries
    the usage as `e.usage`.
    Extra kwargs (temperature, max_tokens, api_base, timeout, ...) go straight to litellm.completion.
    """
    content = [{"type": "text", "text": prompt}] + [_image_part(img) for img in images]
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": content}],
        **kwargs,
    )
    usage = _usage(response)
    try:
        return parse_json(response.choices[0].message.content or ""), usage
    except Exception as e:
        e.usage = usage
        raise
