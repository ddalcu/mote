"""Image chat regression test for one local Qwen4 server with a projector.

    python -I tests/vision_api.py 18091    # needs Pillow with JPEG and WebP

A 4096-token context covers the largest picture. Test an already running server
so the same checks work with resident and streamed projectors.
"""
import base64
import http.client
import io
import json
import re
import sys
import time

from PIL import Image

port = int(sys.argv[1])
colors = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220), "yellow": (240, 210, 40)}
four = ["red", "green", "blue", "yellow"]
reverse = ["blue", "yellow", "green", "red"]
prompt = "Name the colours of the four quadrants: top-left, top-right, bottom-left, bottom-right. Four words."


def pic(order, fmt="PNG", w=448, h=320):
    image = Image.new("RGB", (w, h))
    for i, color in enumerate(order):
        x, y = (i % 2) * (w // 2), (i // 2) * (h // 2)
        image.paste(colors[color], (x, y, x + w // 2, y + h // 2))
    data = io.BytesIO()
    image.save(data, fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(data.getvalue()).decode()


def chat(urls, text=prompt, expected=200):
    started = time.monotonic()
    content = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    content.append({"type": "text", "text": text})
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 256, "reasoning_effort": "off"}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == expected, (resp.status, data)
        if expected != 200:
            print(expected, data["error"]["message"])
            return data
        answer = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f"{usage['prompt_tokens']} tokens ({cached} cached), {time.monotonic() - started:.3f} s, {answer[-100:]!r}")
        return answer.lower(), usage["prompt_tokens"], cached
    finally:
        conn.close()


def check(urls, order, question=prompt):
    answer, seen, cached = chat(urls, question)
    # Small quants sometimes explain their choices before giving the list.
    found = re.findall(r"red|green|blue|yellow", answer)
    assert found[-len(order):] == order, (order, answer)
    return seen, cached


png = pic(four)
seen, _ = check([png], four)
assert seen > 140
assert check([png], four)[1] == seen - 1
assert check([pic(reverse)], reverse)[1] < 8
check([pic(four, "JPEG")], four)
check([pic(reverse, "WEBP")], reverse)
check([pic(["red"] * 4), pic(["blue"] * 4)], ["red", "blue"],
      "What is the color of the first picture, and the color of the second? Answer with two color names in order.")

for url in ("data:image/png;base64,ZmFrZQ==", "data:image/jpeg;base64,%%%", "https://example.invalid/no.png",
            "data:image/png;base64,iVBORw0KGgo=", "data:image/jpeg;base64,/9j/"):
    error = chat([url], expected=400)["error"]
    assert error["type"] == "invalid_request_error"

# Grow the cache before requesting the maximum grid. This also crosses chunk
# boundaries on smaller cards. Then check that the text classifier still works.
assert check([pic(four, w=1536, h=1536)], four)[0] == seen + 2304 - 140
assert chat([], "What is 12+5? Give the number only.")[0].strip().rstrip(".") == "17"
print("Image chat passed")
