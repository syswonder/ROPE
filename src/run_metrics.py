TOKEN_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "num_requests",
    "cache_hit_requests",
    "usage_unavailable_requests",
)


def empty_token_usage():
    return {key: 0 for key in TOKEN_USAGE_KEYS}


def normalize_token_usage(usage=None, *, cache_hit=False, logical_request=False):
    normalized = empty_token_usage()
    if usage is not None:
        for key in TOKEN_USAGE_KEYS:
            value = (
                usage.get(key, 0)
                if isinstance(usage, dict)
                else getattr(usage, key, 0)
            )
            normalized[key] = int(value or 0)
    if normalized["total_tokens"] == 0:
        normalized["total_tokens"] = (
            normalized["prompt_tokens"] + normalized["completion_tokens"]
        )
    if logical_request and normalized["num_requests"] == 0:
        normalized["num_requests"] = 1
    if cache_hit:
        normalized["cache_hit_requests"] = max(
            normalized["cache_hit_requests"], 1 if logical_request else 0
        )
    return normalized


def token_usage_from_response(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        normalized = normalize_token_usage(logical_request=True)
        normalized["usage_unavailable_requests"] = 1
        return normalized
    normalized = normalize_token_usage(usage, logical_request=True)
    return normalized


def unavailable_token_usage(*, cache_hit=False):
    usage = normalize_token_usage(cache_hit=cache_hit, logical_request=True)
    usage["usage_unavailable_requests"] = 1
    return usage


def add_token_usage(*usages):
    total = empty_token_usage()
    for usage in usages:
        normalized = normalize_token_usage(usage)
        for key in TOKEN_USAGE_KEYS:
            total[key] += normalized[key]
    return total


def aggregate_token_usage(records, key="llm_token_usage"):
    return add_token_usage(
        *(
            record.get(key)
            for record in records
            if isinstance(record, dict) and record.get(key)
        )
    )


def infer_with_token_usage(llm, messages):
    infer_with_usage = getattr(llm, "infer_with_token_usage", None)
    if infer_with_usage is not None:
        text, usage = infer_with_usage(messages)
        return text, normalize_token_usage(usage, logical_request=True)
    return llm.infer(messages), unavailable_token_usage()


def round_seconds(value):
    return round(float(value or 0.0), 4)
