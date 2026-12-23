#!/bin/sh
# End-to-end HTTP protocol tests against the host sglang launch_server
# (CPU sim).  Uses the tiny random-weight fixture, so assertions are
# structural (schema / streaming / usage / radix reuse / errors /
# concurrency), not semantic.
# Usage: scripts/test_http.sh [model]   (default ../vLLM/tests/fixtures/gguf/tiny.gguf)
set -e
cd "$(dirname "$0")/.."
. scripts/build_host_modules.sh
"$PY" -c "import sys; sys.path.insert(0, 'tests'); import helpers; helpers.ensure_fixtures()" >/dev/null
MODEL=${1:-../vLLM/tests/fixtures/gguf/tiny.gguf}
PORT=8094
BASE=http://127.0.0.1:$PORT

"$PY" -m sglang.launch_server --model-path "$MODEL" --port $PORT \
    --served-model-name tiny --page-size 4 \
    >/tmp/sglang_http_test.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
i=0
while ! "$PY" -c "import urllib.request,sys; urllib.request.urlopen('$BASE/health',timeout=2)" >/dev/null 2>&1; do
    i=$((i+1)); [ $i -gt 60 ] && { echo "server did not come up"; cat /tmp/sglang_http_test.log; exit 1; }
    sleep 0.5
done

"$PY" - "$BASE" "$MODEL" <<'EOF'
import json, sys, threading, urllib.request, urllib.error

base, model = sys.argv[1], sys.argv[2]
npass = nfail = 0

def check(name, ok, extra=""):
    global npass, nfail
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name,
                           ("  " + extra) if extra else ""))
    npass += ok; nfail += (not ok)

def post(path, body, timeout=120):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def get(path):
    return urllib.request.urlopen(base + path, timeout=30)

def jpost(path, body):
    return json.loads(post(path, body).read().decode())

def sse(resp):
    events = []
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            events.append("[DONE]"); break
        events.append(json.loads(payload))
    return events

# 1. health + model info
check("health", get("/health").status == 200)
info = json.loads(get("/get_model_info").read())
check("get_model_info", info["model_path"] == model and info["is_generation"])

# 2. native /generate
prompt = "Hello, my name is"
body = {"text": prompt, "sampling_params": {"temperature": 0.0,
                                            "max_new_tokens": 8}}
out = jpost("/generate", body)
mi = out["meta_info"]
check("generate schema", isinstance(out["text"], str) and
      len(out["output_ids"]) == 8 and mi["prompt_tokens"] == len(prompt) and
      mi["completion_tokens"] == 8 and mi["finish_reason"]["type"] == "length")
check("generate cached_tokens cold", mi["cached_tokens"] == 0)

# 3. greedy determinism + radix reuse
out2 = jpost("/generate", body)
check("greedy determinism", out2["output_ids"] == out["output_ids"])
check("radix reuse cached_tokens", out2["meta_info"]["cached_tokens"] > 0)

# 4. flush_cache drops the tree
fl = jpost("/flush_cache", {})
out3 = jpost("/generate", body)
check("flush_cache", fl["success"] and fl["flushed_pages"] > 0 and
      out3["meta_info"]["cached_tokens"] == 0)

# 5. input_ids path
ids = list(prompt.encode())
out4 = jpost("/generate", {"input_ids": ids,
                           "sampling_params": {"temperature": 0.0,
                                               "max_new_tokens": 8}})
check("input_ids", out4["output_ids"] == out["output_ids"])

# 6. native streaming: cumulative text, [DONE] terminator
ev = sse(post("/generate", dict(body, stream=True)))
check("generate SSE", ev[-1] == "[DONE]" and
      ev[-2]["text"] == out["text"] and
      all(isinstance(e["text"], str) for e in ev[:-1]))

# 7. OpenAI surface
models = json.loads(get("/v1/models").read())
check("v1/models", models["data"][0]["id"] == "tiny")
chat = jpost("/v1/chat/completions",
             {"model": "tiny", "messages": [{"role": "user", "content": "Hi"}],
              "temperature": 0.0, "max_tokens": 8})
u = chat["usage"]
check("chat schema+usage", chat["object"] == "chat.completion" and
      chat["choices"][0]["message"]["role"] == "assistant" and
      u["completion_tokens"] == 8 and
      u["total_tokens"] == u["prompt_tokens"] + 8)
ev = sse(post("/v1/chat/completions",
              {"model": "tiny", "messages": [{"role": "user", "content": "Hi"}],
               "temperature": 0.0, "max_tokens": 8, "stream": True}))
text = "".join(e["choices"][0]["delta"].get("content", "")
               for e in ev[:-1])
check("chat SSE", ev[-1] == "[DONE]" and text == chat["choices"][0]["message"]["content"] and
      ev[-2]["choices"][0]["finish_reason"] == "length")
ev = sse(post("/v1/completions",
              {"model": "tiny", "prompt": prompt, "temperature": 0.0,
               "max_tokens": 8, "stream": True}))
check("completions SSE", ev[-1] == "[DONE]" and
      "".join(e["choices"][0]["text"] for e in ev[:-1]) == out["text"])

# 8. errors
try:
    post("/generate", {"text": "Hi", "sampling_params": {"n": 2}})
    check("rejects n>1", False)
except urllib.error.HTTPError as e:
    check("rejects n>1", e.code == 400)
try:
    get("/nope")
    check("404 unknown route", False)
except urllib.error.HTTPError as e:
    check("404 unknown route", e.code == 404)

# 9. concurrent requests share one batching scheduler
results = [None, None]
def worker(i):
    results[i] = jpost("/generate",
                       {"text": prompt + ("!" * i),
                        "sampling_params": {"temperature": 0.0,
                                            "max_new_tokens": 8}})
ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
check("concurrent batching", all(r and len(r["output_ids"]) == 8
                                 for r in results) and
      results[0]["output_ids"] != results[1]["output_ids"])

print("%d passed, %d failed" % (npass, nfail))
sys.exit(1 if nfail else 0)
EOF