from pathlib import Path

path = Path("app/services/llm.py")
content = path.read_text(encoding="utf-8")

helper = '''
# =========================================================
# CAPACITY-AWARE REQUEST SIZING
#
# 400 "max_tokens must be <= N"  -> clamp to the model's cap.
# 413 "Limit X, Requested Y"     -> TPM counts input + reserved
#                                   output, so cut output first
#                                   (no information loss). Only
#                                   an input-token metric (ITPM)
#                                   requires trimming content.
# 402 credits                    -> never shrink-retried here.
# =========================================================

_MAX_TOKENS_CAP_RE = re.compile(
    r"max_tokens`?\\s*must be less than or equal to\\s*`?(\\d+)",
    re.IGNORECASE,
)
_CAPACITY_LIMIT_RE = re.compile(
    r"Limit\\s+(\\d+),\\s*Requested\\s+(\\d+)",
    re.IGNORECASE,
)
_INPUT_METRIC_RE = re.compile(
    r"input tokens per minute|\\bITPM\\b",
    re.IGNORECASE,
)

CHARS_PER_TOKEN = 4
MIN_OUTPUT_TOKENS = 512
MAX_CAPACITY_ATTEMPTS = 3


def _approx_tokens(messages) -> int:
    total = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        body = message.get("content")
        if isinstance(body, str):
            total += len(body)
        elif isinstance(body, list):
            for part in body:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return max(1, total // CHARS_PER_TOKEN)


def _trim_messages(messages, target_tokens: int):
    """
    Reduce the longest text message until the estimated input fits.
    Keeps the head and tail so instructions and output schema survive.
    The elision is marked so it is never silent.
    """
    trimmed = [
        dict(message) if isinstance(message, dict) else message
        for message in (messages or [])
    ]

    while _approx_tokens(trimmed) > target_tokens:
        index, longest = -1, 0
        for position, message in enumerate(trimmed):
            if not isinstance(message, dict):
                continue
            body = message.get("content")
            if isinstance(body, str) and len(body) > longest:
                index, longest = position, len(body)

        if index < 0 or longest <= 1200:
            break

        excess = _approx_tokens(trimmed) - target_tokens
        cut = min(longest - 1000, max(400, excess * CHARS_PER_TOKEN))
        if cut <= 0:
            break

        body = trimmed[index]["content"]
        keep = longest - cut
        head = int(keep * 0.7)
        tail = keep - head
        trimmed[index]["content"] = (
            body[:head]
            + "\\n\\n[...content elided to fit provider capacity...]\\n\\n"
            + (body[-tail:] if tail > 0 else "")
        )

    return trimmed


def _create_with_capacity_retry(client, request_params, provider, model_name):
    """
    Bounded retry that resizes a request to the provider's actual limits
    instead of abandoning a model that could have served a smaller request.
    """
    params = dict(request_params)
    last_error = None

    for attempt in range(MAX_CAPACITY_ATTEMPTS):
        try:
            return client.chat.completions.create(**params)

        except APIStatusError as error:
            if error.status_code not in (400, 413):
                raise

            message = _extract_error_message(error)
            input_tokens = _approx_tokens(params.get("messages"))
            current_max = int(params.get("max_tokens") or 0)

            new_max = None
            new_input = input_tokens
            reason = ""

            cap = _MAX_TOKENS_CAP_RE.search(message)
            if cap and current_max > int(cap.group(1)):
                new_max = int(cap.group(1))
                reason = f"clamped max_tokens to model cap {new_max}"

            else:
                limits = _CAPACITY_LIMIT_RE.search(message)
                if limits:
                    limit = int(limits.group(1))
                    requested = int(limits.group(2))

                    if requested > limit:
                        if _INPUT_METRIC_RE.search(message):
                            new_input = int(limit * 0.85)
                            new_max = current_max
                            reason = (
                                f"input budget {input_tokens}->{new_input} "
                                f"(input-token limit {limit})"
                            )
                        else:
                            headroom = limit - input_tokens
                            if headroom >= MIN_OUTPUT_TOKENS:
                                new_max = min(
                                    current_max,
                                    int(headroom * 0.9),
                                )
                                reason = (
                                    f"output budget {current_max}->{new_max} "
                                    f"(limit {limit}, no content loss)"
                                )
                            else:
                                new_input = int(limit * 0.6)
                                new_max = max(
                                    MIN_OUTPUT_TOKENS,
                                    limit - new_input,
                                )
                                reason = (
                                    f"input->{new_input}, output->{new_max} "
                                    f"(limit {limit})"
                                )

            if new_max is None or new_max < MIN_OUTPUT_TOKENS:
                raise

            unchanged = (
                new_max == current_max
                and new_input >= input_tokens
            )
            if unchanged:
                raise

            params["max_tokens"] = new_max
            if new_input < input_tokens:
                params["messages"] = _trim_messages(
                    params.get("messages"),
                    new_input,
                )

            logger.warning(
                "Capacity retry %s/%s (attempt %d): %s",
                provider,
                model_name,
                attempt + 1,
                reason,
            )

            last_error = error

    if last_error is not None:
        raise last_error

    raise RuntimeError(
        "Capacity retry exhausted without a response."
    )


'''

anchor = "def create_chat_completion("
if "_create_with_capacity_retry" not in content and anchor in content:
    content = content.replace(anchor, helper.lstrip("\n") + anchor, 1)
    print("[1/2] added capacity-aware retry helper")
else:
    print("[1/2] helper already present or anchor missing")

old_call = """            response = client.chat.completions.create(
                **request_params
            )"""
new_call = """            response = _create_with_capacity_retry(
                client,
                request_params,
                provider,
                model_name,
            )"""

if old_call in content:
    content = content.replace(old_call, new_call)
    print("[2/2] request path now resizes instead of abandoning the model")
else:
    print("[2/2] call site not found")

path.write_text(content, encoding="utf-8")
print("Done.")
