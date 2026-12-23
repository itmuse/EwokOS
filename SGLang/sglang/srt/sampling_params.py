"""Sampling-params dict -> the vLLM subset's validated SamplingParams.

Upstream SGLang takes a plain dict; the subset accepts max_new_tokens,
temperature, top_p, top_k (-1 = all), stop, ignore_eos and the three
penalties.  n / parallel_sample_num are rejected honestly (one sampled
continuation per request, see README); unknown keys raise TypeError.
"""

from vllm.sampling_params import SamplingParams

_KEYS = {"max_new_tokens", "temperature", "top_p", "top_k", "stop",
         "ignore_eos", "presence_penalty", "frequency_penalty",
         "repetition_penalty", "seed"}


def params_from_dict(d):
    if d is None:
        d = {}
    if isinstance(d, SamplingParams):
        if d.n != 1:
            raise ValueError("n > 1 is not supported by the SGLang subset")
        return d
    if not isinstance(d, dict):
        raise TypeError("sampling_params must be a dict")
    unknown = set(d) - _KEYS
    if unknown:
        if "n" in unknown or "parallel_sample_num" in unknown:
            raise TypeError("parallel sampling (n/parallel_sample_num) is "
                            "not supported by the SGLang subset")
        raise TypeError("unsupported sampling_params fields: %s"
                        % ", ".join(sorted(unknown)))
    top_k = d.get("top_k", -1)
    if top_k == -1:
        top_k = 0           # vLLM subset: 0 disables top-k
    return SamplingParams(
        n=1,
        max_tokens=d.get("max_new_tokens", 16),
        temperature=d.get("temperature", 1.0),
        top_p=d.get("top_p", 1.0),
        top_k=top_k,
        stop=d.get("stop"),
        ignore_eos=d.get("ignore_eos", False),
        presence_penalty=d.get("presence_penalty", 0.0),
        frequency_penalty=d.get("frequency_penalty", 0.0),
        repetition_penalty=d.get("repetition_penalty", 1.0),
        seed=d.get("seed"))