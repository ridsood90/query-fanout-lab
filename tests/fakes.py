"""Stand-ins for the model and for Wikipedia, so tests need no Ollama and no internet."""

import json


class Crash(BaseException):
    """Simulates the process dying. Not an Exception, so the pipeline does not catch it."""


class FakeClient:
    """Plays all three model roles. It tells them apart by the request it receives."""

    def __init__(self, crash_on_summary=None):
        self.crash_on_summary = crash_on_summary
        self.summaries = 0
        self.models_used = []

    async def chat(self, model, messages, options=None, think=None, format=None):
        self.models_used.append(model)
        user = messages[-1]["content"]
        if "standalone question" in messages[0]["content"]:  # follow-up rewrite step
            return self._reply(user.split("Latest message: ")[-1] + " (rewritten)", user)
        if format is not None:  # planner: split the question on " and "
            parts = [p.strip(" ?") for p in user.replace(",", " and").split(" and ") if p.strip(" ?")]
            return self._reply(json.dumps({"queries": parts or [user]}), user)
        if user.startswith("Search query:"):  # small model: a short summary
            self.summaries += 1
            if self.crash_on_summary == self.summaries:
                raise Crash()
            query = user.split("\n")[0].removeprefix("Search query: ")
            return self._reply(f"Summary about {query}.", user)
        return self._reply(user[user.index("\n\n") + 2:], user)  # collate / baseline: echo the material

    @staticmethod
    def _reply(text, prompt):
        return {"message": {"content": text}, "prompt_eval_count": len(prompt) // 4, "eval_count": 10}


class FakeSource:
    def __init__(self, text_len=3000, fail_on=None):
        self.text_len = text_len
        self.fail_on = fail_on
        self.queries = []

    async def fetch(self, query):
        self.queries.append(query)
        if self.fail_on and self.fail_on in query:
            raise ConnectionError("no network")
        return (f"{query} " * 1000)[: self.text_len]
