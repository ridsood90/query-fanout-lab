"""One place that calls the model and counts tokens."""

import asyncio


class LLM:
    def __init__(self, client, timeout_s: float = 120.0, num_ctx: int = 8192):
        self.client = client
        self.timeout_s = timeout_s
        # Set num_ctx explicitly: Ollama's default can silently cut long prompts.
        self.num_ctx = num_ctx

    async def ask(self, model: str, system: str, user: str, fmt: dict | None = None):
        """Return (reply_text, tokens_used). tokens = prompt tokens + generated tokens."""
        extra = {"format": fmt} if fmt else {}
        response = await asyncio.wait_for(
            self.client.chat(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                options={"temperature": 0, "num_ctx": self.num_ctx},
                think=False,
                **extra,
            ),
            self.timeout_s,
        )
        tokens = (response.get("prompt_eval_count") or 0) + (response.get("eval_count") or 0)
        return response["message"]["content"] or "", tokens
