"""Offline generate demo for the SGLang subset.

Usage: python3 generate.py MODEL [--device cpu|kuda] [--max-new-tokens N]
MODEL is a .gguf file, an HF directory (config.json + model.safetensors)
or a .npz fixture with a config.json sidecar (vLLM scripts/make_fixtures.py).
Installed to site-packages/sglang/examples/generate.py by projects/SGLang.
"""

import sys

from sglang import Engine


def main(argv):
    device = "cpu"
    max_new_tokens = 16
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--device":
            device = argv[i + 1]
            i += 2
        elif argv[i] == "--max-new-tokens":
            max_new_tokens = int(argv[i + 1])
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 1:
        print("usage: python3 generate.py MODEL [--device cpu|kuda] "
              "[--max-new-tokens N]")
        return 1
    engine = Engine(args[0], device=device)
    prompts = ["Hello, my name is", "The capital of France is"]
    params = {"temperature": 0.0, "max_new_tokens": max_new_tokens}
    for prompt, out in zip(prompts, engine.generate(prompts, params)):
        mi = out["meta_info"]
        print("prompt: %r" % prompt)
        print("  %r (%s, cached_tokens=%d)"
              % (out["text"], mi["finish_reason"]["type"],
                 mi["cached_tokens"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))