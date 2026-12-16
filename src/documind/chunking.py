def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most size characters, each starting a step (size - overlap) after the previous one. Raises ValueError for invalid size/overlap."""
    if size < 1:
        raise ValueError(f"Size: {size} must not be less than 1.")
    if overlap < 0:
        raise ValueError(f"Overlap: {overlap} must not be negative.")
    if overlap >= size:
        raise ValueError(f"Overlap: {overlap} must be greater than size: {size}.")
    
    step = size - overlap

    start = 0
    chunks = []

    while start < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)
        if start + size >= len(text):
            break
        start += step

    return chunks