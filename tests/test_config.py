from pydantic import BaseModel

import config


class Dummy(BaseModel):
    a: int


def test_build_llm_adds_fallback_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaTESTKEY1234567890")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")
    config.get_settings.cache_clear()
    try:
        llm = config.build_llm()
        assert type(llm).__name__ == "RunnableWithFallbacks"
        assert llm.runnable.model.endswith("gemini-3.5-flash-lite")
        assert llm.fallbacks[0].model.endswith("gemini-3.1-flash-lite")
        # structured output and tool binding keep working through the fallback wrapper
        assert type(llm.with_structured_output(Dummy)).__name__ == "RunnableWithFallbacks"
        assert type(llm.bind_tools([Dummy])).__name__ == "RunnableWithFallbacks"
    finally:
        config.get_settings.cache_clear()


def test_mask_secret():
    assert config.mask_secret("AIzaABCDEFGHIJK1234") == "AIza...1234"
    assert config.mask_secret(None) == "<not set>"
