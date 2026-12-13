"""Chat in the terminal. Every message is answered with query fan-out.

    PYTHONPATH=src python scripts/chat.py
    PYTHONPATH=src python scripts/chat.py --compare    # also run the big model alone, to compare tokens

Commands: /clear forgets the conversation, /quit exits.
Each turn is appended to chat_log.jsonl, so you can read the transcripts later.
"""

import argparse
import asyncio
import json

import ollama

from query_fanout_lab.chatbot import ask
from query_fanout_lab.llm import LLM
from query_fanout_lab.wikipedia import WikipediaSource


def show(turn: dict, ratio: float) -> None:
    if turn["standalone"] != turn["message"]:
        print(f"  (understood as: {turn['standalone']})")
    print(f"  searched: {' | '.join(turn['queries'])}")
    if turn["pages"]:
        print(f"  pages:    {' · '.join(turn['pages'])}")
    if turn["failed"]:
        print(f"  {turn['failed']} lookup(s) failed")
    print(f"\n{turn['answer']}\n")
    cost = turn["big_tokens"] + turn["small_tokens"] * ratio
    print(f"  [big {turn['big_tokens']} tok · small {turn['small_tokens']} tok · "
          f"cost {cost:.0f} units · {turn['seconds']} s]")
    if "baseline_big_tokens" in turn:
        base = turn["baseline_big_tokens"]
        saved = 100 * (1 - cost / base) if base else 0.0
        print(f"  [big model alone would use {base} tok (this turn saved {saved:.0f}%)]")


async def main(args) -> None:
    llm = LLM(ollama.AsyncClient(), timeout_s=args.timeout, num_ctx=args.num_ctx)
    for model in (args.big_model, args.small_model):  # load both models before the first question
        await llm.ask(model, "Reply briefly.", "hi")
    source = WikipediaSource(pages=args.pages, max_chars=args.max_chars)

    history: list[tuple[str, str]] = []
    print("Ask a question. /clear forgets the conversation, /quit exits.")
    while True:
        try:
            message = (await asyncio.to_thread(input, "\nyou> ")).strip()
        except EOFError:
            break
        if not message:
            continue
        if message in ("/quit", "/exit"):
            break
        if message == "/clear":
            history.clear()
            print("(conversation cleared)")
            continue

        turn = await ask(llm, args.big_model, args.small_model, source, message, history,
                         workers=args.workers, max_subqueries=args.max_subqueries,
                         compare=args.compare)
        show(turn, args.ratio)
        history.append((message, turn["answer"]))
        with open(args.log, "a") as f:
            f.write(json.dumps(turn) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--big-model", default="qwen3:8b")
    parser.add_argument("--small-model", default="qwen3:1.7b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-subqueries", type=int, default=5)
    parser.add_argument("--pages", type=int, default=1)
    parser.add_argument("--max-chars", type=int, default=2500)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--ratio", type=float, default=0.2, help="small-model cost relative to big (assumption)")
    parser.add_argument("--compare", action="store_true", help="also run the big model alone and show its tokens")
    parser.add_argument("--log", default="chat_log.jsonl")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        print("\nbye")
