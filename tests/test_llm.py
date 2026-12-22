import json

import pytest

try:  # openai 3.x ships its own copy of the HTTP library, older versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx

from boostlens.llm import LLM, Completion, LLMError, LLMSettings, OpenAICompatible

KEY = "sk-test-SECRET123"
ENV_NAMES = [
    "BOOSTLENS_LLM_BASE_URL",
    "BOOSTLENS_LLM_API_KEY",
    "BOOSTLENS_LLM_MODEL",
    "BOOSTLENS_LLM_REASONING_EFFORT",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No real variables and no real .env file can leak into these tests."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def make_client(handler, **kwargs):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    kwargs.setdefault("model", "m")
    kwargs.setdefault("api_key", KEY)
    kwargs.setdefault("base_url", "https://example.test/v1")
    return OpenAICompatible(http_client=http, **kwargs)


def answer(content='{"ok": true}', usage=None):
    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return httpx.Response(200, json=body)


def test_request_shape_and_usage():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return answer(
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 30},
            }
        )

    client = make_client(handler)
    done = client.complete("be brief", "hello")
    body = seen["body"]
    assert body["model"] == "m"
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "temperature" not in body
    assert "reasoning_effort" not in body
    assert seen["auth"] == f"Bearer {KEY}"
    assert done == Completion('{"ok": true}', 100, 40, 30)


def test_reasoning_effort_sent_only_when_set():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return answer()

    make_client(handler, reasoning_effort="low").complete("s", "u")
    assert seen["body"]["reasoning_effort"] == "low"


def test_key_is_hidden_in_repr_and_errors():
    def handler(request):
        return httpx.Response(
            401, json={"error": {"message": f"Incorrect API key provided: {KEY}", "type": "x"}}
        )

    client = make_client(handler)
    assert KEY not in repr(client)
    with pytest.raises(LLMError) as raised:
        client.complete("s", "u")
    assert KEY not in str(raised.value)
    assert "401" in str(raised.value)
    assert KEY not in repr(raised.value.__cause__) and raised.value.__cause__ is None


def test_models_lists_ids():
    def handler(request):
        data = [{"id": "b", "object": "model", "created": 0, "owned_by": "x"}]
        data.append({"id": "a", "object": "model", "created": 0, "owned_by": "x"})
        return httpx.Response(200, json={"object": "list", "data": data})

    assert make_client(handler).models() == ["a", "b"]


def test_cost_needs_prices():
    client = make_client(lambda r: answer(), price_input=1.0, price_output=2.0)
    assert client.cost(Completion("", 1_000_000, 500_000)) == 2.0
    assert make_client(lambda r: answer()).cost(Completion("", 5, 5)) is None


def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("BOOSTLENS_LLM_MODEL", "from-env")
    client = OpenAICompatible(base_url="https://example.test/v1")
    assert client.model == "from-env"
    assert client._key == KEY
    assert KEY not in repr(LLMSettings())  # SecretStr


def test_boostlens_name_wins_over_openai_name(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other")
    monkeypatch.setenv("BOOSTLENS_LLM_API_KEY", KEY)
    assert LLMSettings().api_key.get_secret_value() == KEY


def test_dotenv_file_is_read(tmp_path):
    (tmp_path / ".env").write_text(
        f"BOOSTLENS_LLM_API_KEY={KEY}\nBOOSTLENS_LLM_MODEL=from-file\nUNRELATED=1\n"
    )
    settings = LLMSettings()
    assert settings.model == "from-file"
    assert settings.api_key.get_secret_value() == KEY


def test_missing_key_or_model_raises_clear_error():
    with pytest.raises(LLMError, match="API key"):
        OpenAICompatible(model="m")
    with pytest.raises(LLMError, match="model name"):
        OpenAICompatible(api_key=KEY)


def test_client_satisfies_the_protocol():
    assert isinstance(make_client(lambda r: answer()), LLM)
