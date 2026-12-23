"""Chat demo for the SGLang subset (RadixAttention multi-turn reuse).

Usage: python3 chat.py MODEL [--device cpu|kuda]
Each turn re-sends the whole conversation; the radix cache skips the
shared prefix, which the cached_tokens meta field reports.
Installed to site-packages/sglang/examples/chat.py by projects/SGLang.
"""

import sys

from sglang import Engine


def main(argv):
    device = "cpu"
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--device":
            device = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 1:
        print("usage: python3 chat.py MODEL [--device cpu|kuda]")
        return 1
    engine = Engine(args[0], device=device)
    messages = []
    for turn in ("Hello! Who are you?", "Tell me a short story."):
        messages.append({"role": "user", "content": turn})
        out = engine.chat(messages, {"temperature": 0.0,
                                     "max_new_tokens": 24})
        reply = out["text"]
        messages.append({"role": "assistant", "content": reply})
        print("user: %s" % turn)
        print("assistant: %r (cached_tokens=%d)"
              % (reply, out["meta_info"]["cached_tokens"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))