"""SGLang-compatible serving subset for EwokOS on the vLLM/torch/KUDA stack.

Promise surface: Engine offline inference with RadixAttention prefix
caching, a cache-aware LPM continuous-batching scheduler, and
python3 -m sglang.launch_server (native /generate + OpenAI routes).
The model executor, loaders, tokenizer and sampler come from the vLLM
subset (projects/vLLM).  See projects/SGLang/README.md for the full
promise/deviation table.
"""

from .srt.entrypoints.engine import Engine
from .srt.server_args import ServerArgs
from .srt.mem_cache.radix_cache import RadixCache
from .srt.managers.scheduler import Scheduler

__version__ = "0.1.0+ewokos"

__all__ = ["Engine", "ServerArgs", "RadixCache", "Scheduler", "__version__"]