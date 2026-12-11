"""Per-request LLM settings for the Streamlit BYOK workflow.

Credentials stay outside LangGraph state, progress callbacks and result history.
"""
from __future__ import annotations

from dataclasses import dataclass, field


PROVIDER_DEFAULTS = {
    "glm": ("https://open.bigmodel.cn/api/paas/v4/", "glm-5.3"),
    "deepseek": ("https://api.deepseek.com", "deepseek-chat"),
}


@dataclass(frozen=True, repr=False)
class RuntimeLLMSettings:
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    model: str
    fallback_api_key: str = field(default="", repr=False)
    fallback_base_url: str = ""
    fallback_model: str = ""


def personal_llm_settings(
    provider: str,
    api_key: str,
    model: str = "",
    fallback_api_key: str = "",
) -> RuntimeLLMSettings:
    """Accept user keys for supported hosts; never accept an arbitrary server URL."""
    provider = provider.strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError("仅支持 GLM 或 DeepSeek")
    api_key = api_key.strip()
    if not api_key:
        raise ValueError("请填写当前供应商的 API Key")
    if any(char.isspace() for char in api_key):
        raise ValueError("API Key 不能包含空白字符")
    base_url, default_model = PROVIDER_DEFAULTS[provider]
    model = model.strip() or default_model
    if not model or len(model) > 128 or any(char.isspace() for char in model):
        raise ValueError("模型名称无效")
    fallback_api_key = fallback_api_key.strip() if provider == "glm" else ""
    if fallback_api_key and any(char.isspace() for char in fallback_api_key):
        raise ValueError("回退 API Key 不能包含空白字符")
    fallback_url, fallback_model = PROVIDER_DEFAULTS["deepseek"]
    return RuntimeLLMSettings(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        fallback_api_key=fallback_api_key,
        fallback_base_url=fallback_url if fallback_api_key else "",
        fallback_model=fallback_model if fallback_api_key else "",
    )
