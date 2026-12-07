import tiktoken

_ENCODER = tiktoken.get_encoding("cl100k_base")


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    tokens = _ENCODER.encode(text)
    return _ENCODER.decode(tokens[:max_tokens]) if len(tokens) > max_tokens else text


def truncate_lines_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate a header + one-entry-per-line block, keeping only whole lines."""
    header, *entries = text.splitlines()
    kept = [header]
    total = len(_ENCODER.encode(header))
    for entry in entries:
        entry_tokens = len(_ENCODER.encode(entry))
        if total + entry_tokens > max_tokens:
            break
        kept.append(entry)
        total += entry_tokens
    return "\n".join(kept)
