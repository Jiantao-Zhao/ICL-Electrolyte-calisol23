"""Quick smoke test for the DeepSeek API.

Reads DEEPSEEK_API_KEY and DEEPSEEK_MODEL from environment (or .env if
present) and sends a minimal chat completion request to verify connectivity,
authentication, and model availability.
"""

import os
import sys
import time

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def load_dotenv_if_present(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def main() -> int:
    load_dotenv_if_present(os.path.join(os.path.dirname(__file__), "..", ".env"))

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    model = os.environ.get("DEEPSEEK_MODEL")

    if not api_key:
        print("[FAIL] DEEPSEEK_API_KEY is not set.")
        return 1
    if not model:
        print("[FAIL] DEEPSEEK_MODEL is not set.")
        return 1

    print(f"[INFO] Endpoint : {DEEPSEEK_BASE_URL}")
    print(f"[INFO] Model    : {model}")
    print(f"[INFO] Key      : {api_key[:6]}...{api_key[-4:]}")

    try:
        from openai import OpenAI
    except ImportError:
        print("[FAIL] openai package not installed. Run: pip install openai")
        return 1

    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)

    prompt = "Reply with exactly the word: pong"
    print(f"[INFO] Prompt   : {prompt!r}")

    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a connectivity test."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=256,
            temperature=0.0,
        )
    except Exception as e:
        print(f"[FAIL] API call raised: {type(e).__name__}: {e}")
        return 1

    elapsed = time.time() - t0
    msg = resp.choices[0].message
    content = (msg.content or "").strip()
    reasoning = getattr(msg, "reasoning_content", None)
    finish_reason = resp.choices[0].finish_reason
    usage = getattr(resp, "usage", None)

    print(f"[OK]   Latency  : {elapsed:.2f}s")
    print(f"[OK]   Finish   : {finish_reason}")
    print(f"[OK]   Response : {content!r}")
    if reasoning:
        print(f"[OK]   Reasoning: {reasoning!r}")
    if usage is not None:
        print(
            f"[OK]   Tokens   : prompt={usage.prompt_tokens}, "
            f"completion={usage.completion_tokens}, total={usage.total_tokens}"
        )
    print("[OK]   DeepSeek API call succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
