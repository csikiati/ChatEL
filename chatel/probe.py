"""Find out why an OpenAI-compatible API answers one client and not another: send the same short question a few
ways, one thing changed each time, and see which ones get a first piece of answer. The key is never printed."""
import json
import socket
import time
import urllib.error
import urllib.request

from . import llm

QUESTION = [dict(role="user", content="Say hello in three words.")]


def _urllib(url, key, body, ua, timeout):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Authorization": "Bearer " + key}
    if ua:
        headers["User-Agent"] = ua
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if _piece(raw):
                return
    raise RuntimeError("the stream ended with no answer")


def _requests(url, key, body, ua, timeout):
    import requests
    headers = {"Accept": "text/event-stream", "Authorization": "Bearer " + key}
    with requests.post(url, headers=headers, json=body, stream=True, timeout=timeout) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} {r.text[:200]}")
        for raw in r.iter_lines():
            if _piece(raw):
                return
    raise RuntimeError("the stream ended with no answer")


def _piece(raw):
    line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
        return False
    try:
        d = json.loads(line[5:])["choices"][0]["delta"]
    except (ValueError, KeyError, IndexError, TypeError):
        return False
    return bool(d.get("content") or d.get("reasoning_content"))


def run(c, timeout=45):
    key = llm.read_key(c.get("api_key_file", "apikey.txt"))
    url = c["base_url"].rstrip("/") + "/chat/completions"
    base = dict(model=c["model"], messages=QUESTION, stream=True, temperature=c.get("temperature", 0.5))
    tries = [
        ("1 as ChatEL asks now", _urllib, dict(base, seed=1, max_tokens=256), None),
        ("2 without seed", _urllib, dict(base, max_tokens=256), None),
        ("3 with max_tokens 1024", _urllib, dict(base, seed=1, max_tokens=1024), None),
        ("4 named user agent", _urllib, dict(base, seed=1, max_tokens=256), "ChatEL/0.2"),
        ("5 your sample's settings", _urllib, dict(base, max_tokens=1024, top_p=1, frequency_penalty=0,
                                                    presence_penalty=0, seed=0), None),
        ("6 requests library", _requests, dict(base, seed=1, max_tokens=256), None),
    ]
    print(f"Probing {url} with {c['model']}, up to {timeout} s each (first piece of answer, thinking counts):")
    for name, fn, body, ua in tries:
        t = time.time()
        try:
            fn(url, key, body, ua, timeout)
            res = f"answers, first piece after {time.time() - t:.1f} s"
        except ImportError:
            res = "skipped (requests is not installed)"
        except urllib.error.HTTPError as ex:
            res = f"HTTP {ex.code} {ex.read().decode('utf-8', 'replace')[:200]}"
        except (TimeoutError, socket.timeout) as ex:
            res = f"nothing within {timeout} s"
        except Exception as ex:                      # report every other failure, keep probing
            name_ = type(ex).__name__
            res = f"nothing within {timeout} s" if "timed out" in str(ex).lower() else f"{name_}: {str(ex)[:200]}"
        print(f"  {name:28s} {res}", flush=True)
    return 0
