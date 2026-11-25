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
    """PNG bytes (or a ready data:/http URL string) -> OpenAI-style image content part."""
    if isinstance(image, (bytes, bytearray)):
        url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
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


def call_llm(prompt: str, images: list, model: str, **kwargs) -> dict:
    """Send the prompt and page images to `model` and return the extracted contract dict.

    Extra kwargs (temperature, max_tokens, api_base, timeout, ...) go straight to litellm.completion.
    """
    content = [{"type": "text", "text": prompt}] + [_image_part(img) for img in images]
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": content}],
        **kwargs,
    )
    return parse_json(response.choices[0].message.content)
