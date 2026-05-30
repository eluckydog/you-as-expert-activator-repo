"""
API client wrapper — supports OpenAI and Ollama backends.

Usage:
    from api_client import LLMClient
    client = LLMClient.from_config("config.yaml")
    response = client.chat("Hello, world!")
"""

import os
import yaml


class LLMClient:
    """Unified LLM API client for OpenAI and Ollama."""

    def __init__(self, provider: str, model: str, temperature: float = 0.9,
                 max_tokens: int = 1024, **kwargs):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra = kwargs

        if provider == "openai":
            self._init_openai(**kwargs)
        elif provider == "ollama":
            self._init_ollama(**kwargs)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def _init_openai(self, openai_api_key: str = None, openai_base_url: str = None, **kwargs):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass openai_api_key.")
        # Handle ${ENV_VAR} syntax in config
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            api_key = os.environ.get(env_var)
            if not api_key:
                raise ValueError(f"Environment variable {env_var} not set.")
        self._client = OpenAI(api_key=api_key, base_url=openai_base_url)

    def _init_ollama(self, ollama_base_url: str = "http://localhost:11434",
                     ollama_model: str = None, **kwargs):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai  (Ollama uses OpenAI-compatible API)")
        self.model = ollama_model or self.model
        self._client = OpenAI(api_key="ollama", base_url=f"{ollama_base_url}/v1")

    @classmethod
    def from_config(cls, config_path: str = "config.yaml") -> "LLMClient":
        """Create client from YAML config file."""
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        api_cfg = cfg.get("api", {})
        exp_cfg = cfg.get("experiment", {})
        return cls(
            provider=api_cfg.get("provider", "openai"),
            model=api_cfg.get("model", "gpt-4o"),
            temperature=exp_cfg.get("temperature", 0.9),
            max_tokens=exp_cfg.get("max_tokens", 1024),
            openai_api_key=api_cfg.get("openai_api_key"),
            openai_base_url=api_cfg.get("openai_base_url"),
            ollama_base_url=api_cfg.get("ollama_base_url"),
            ollama_model=api_cfg.get("ollama_model"),
        )

    def chat(self, prompt: str, system: str = None, temperature: float = None,
             max_tokens: int = None, n: int = 1) -> list[str]:
        """Send a chat completion request. Returns list of response strings.

        Args:
            prompt: User message. Must be a non-empty string.
            system: Optional system message.
            temperature: Override default temperature.
            max_tokens: Override default max_tokens.
            n: Number of completions to sample.

        Returns:
            List of response strings (length n).

        Raises:
            ValueError: If prompt is None or empty.
        """
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # Use timeout to avoid hanging forever
        timeout = 60  # seconds
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                n=n,
                timeout=timeout,
            )
            responses = [choice.message.content for choice in response.choices]
        except Exception as e:
            print(f"API call failed: {type(e).__name__}")
            responses = ["[API_ERROR]"] * n
        return responses
