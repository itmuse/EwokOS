"""ServerArgs — the validated launch_server argument subset.

Upstream ServerArgs carries hundreds of knobs (parallelism, quantization,
speculation, ...); the subset keeps only what the engine honours and
rejects everything else at construction, never silently.
"""


class ServerArgs:

    def __init__(self, model_path, device="cpu", host="127.0.0.1",
                 port=30000, served_model_name=None, page_size=16,
                 num_pages=None, mem_budget_mb=256,
                 disable_radix_cache=False, schedule_policy="lpm",
                 max_running_requests=8, chunked_prefill_size=512,
                 random_seed=None, **kwargs):
        if kwargs:
            raise TypeError("unsupported ServerArgs fields: %s"
                            % ", ".join(sorted(kwargs)))
        if page_size < 1:
            raise ValueError("page_size must be >= 1")
        if schedule_policy not in ("lpm", "fcfs"):
            raise ValueError("schedule_policy must be 'lpm' or 'fcfs'")
        if max_running_requests < 1 or chunked_prefill_size < 1:
            raise ValueError("scheduler limits must be positive")
        if mem_budget_mb <= 0:
            raise ValueError("mem_budget_mb must be positive")
        self.model_path = model_path
        self.device = device
        self.host = host
        self.port = port
        self.served_model_name = served_model_name or model_path
        self.page_size = page_size
        self.num_pages = num_pages
        self.mem_budget_mb = mem_budget_mb
        self.disable_radix_cache = disable_radix_cache
        self.schedule_policy = schedule_policy
        self.max_running_requests = max_running_requests
        self.chunked_prefill_size = chunked_prefill_size
        self.random_seed = random_seed

    def engine_kwargs(self):
        return dict(device=self.device, page_size=self.page_size,
                    num_pages=self.num_pages,
                    mem_budget_mb=self.mem_budget_mb,
                    disable_radix_cache=self.disable_radix_cache,
                    schedule_policy=self.schedule_policy,
                    max_running_requests=self.max_running_requests,
                    chunked_prefill_size=self.chunked_prefill_size,
                    random_seed=self.random_seed)