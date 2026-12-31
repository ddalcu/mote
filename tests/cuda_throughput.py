"""Measure one already running Qwen4 text server. Supply its log, with stderr redirected to it."""

import argparse
import json
from pathlib import Path
import random
import re
import statistics
import time
from urllib.request import Request, urlopen


def ask(port, prompt, limit):
    payload = {
        "model": "mote", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none",
    }
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                  json.dumps(payload).encode(), {"Content-Type": "application/json"})
    first = usage = None
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            if first is None and event.get("choices") and event["choices"][0]["delta"].get("content"):
                first = time.monotonic()
    end = time.monotonic()
    if not first or not usage:
        raise RuntimeError("The response was missing content or usage.")
    return usage, end - first


def measure(port, log):
    ask(port, "What is 2+3? Answer with just the number.", 64)
    rates = []
    topics = ["astronomy", "botany", "sailing", "gardening", "physics", "mountains"]
    for i, topic in enumerate(topics):
        prompt = f"Run {i}. Write a long detailed 2000 word essay about {topic}."
        usage, elapsed = ask(port, prompt, 384)
        if usage["prompt_tokens_details"]["cached_tokens"]:
            raise RuntimeError(f"Cached prompt on {topic}. Restart the server. Got {usage}")
        if usage["completion_tokens"] != 384:
            raise RuntimeError(f"Short completion on {topic}: {usage}")
        rates.append(383 / elapsed)

    start = log.stat().st_size
    for i in range(5):
        sample = random.Random(i).sample(range(100, 999), 800)
        prompt = f"Case {i}. Answer with the last number only. " + " ".join(map(str, sample))
        usage, _ = ask(port, prompt, 8)
        if usage["prompt_tokens"] != 3234 or usage["prompt_tokens_details"]["cached_tokens"]:
            raise RuntimeError(f"Expected a fresh 3,234-token prompt. Restart the server. Got {usage}")

    # The last request can finish streaming just before the log is flushed.
    pattern = rb"3234 prompt tokens \(0 cached\) at (\d+) tok/s"
    with log.open("rb") as f:
        for _ in range(21):
            f.seek(start)
            prefill = [int(n) for n in re.findall(pattern, f.read())]
            if len(prefill) >= 5:
                break
            time.sleep(0.05)
    if len(prefill) != 5:
        raise RuntimeError("Expected five prompt rates. Check the log path and other clients.")
    return {
        "decode": statistics.median(rates), "decode_samples": rates,
        "prefill": statistics.median(prefill), "prefill_samples": prefill,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--port", type=int, default=18091)
    args = parser.parse_args()
    print(json.dumps(measure(args.port, args.log), indent=2))
