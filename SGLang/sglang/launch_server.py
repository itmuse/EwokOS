"""python3 -m sglang.launch_server --model-path PATH [--host H] [--port N]

The EwokOS SGLang subset's server entrypoint (module form: EwokOS execs
only ELF images, no /bin/sh, no shebang -- same convention as upstream
sglang.launch_server and the vLLM subset's api_server).
"""

import argparse

from .srt.server_args import ServerArgs
from .srt.entrypoints.engine import Engine
from .srt.entrypoints.http_server import launch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sglang.launch_server")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--num-pages", type=int, default=None)
    ap.add_argument("--mem-budget-mb", type=int, default=256)
    ap.add_argument("--disable-radix-cache", action="store_true")
    ap.add_argument("--schedule-policy", default="lpm",
                    choices=["lpm", "fcfs"])
    ap.add_argument("--max-running-requests", type=int, default=8)
    ap.add_argument("--chunked-prefill-size", type=int, default=512)
    ap.add_argument("--random-seed", type=int, default=None)
    ns = ap.parse_args(argv)
    args = ServerArgs(
        model_path=ns.model_path, device=ns.device, host=ns.host,
        port=ns.port, served_model_name=ns.served_model_name,
        page_size=ns.page_size, num_pages=ns.num_pages,
        mem_budget_mb=ns.mem_budget_mb,
        disable_radix_cache=ns.disable_radix_cache,
        schedule_policy=ns.schedule_policy,
        max_running_requests=ns.max_running_requests,
        chunked_prefill_size=ns.chunked_prefill_size,
        random_seed=ns.random_seed)
    engine = Engine(args.model_path, **args.engine_kwargs())
    return launch(engine, args)


if __name__ == "__main__":
    raise SystemExit(main())