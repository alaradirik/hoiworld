"""Overlapping timestamp windows at native capture fps."""


def make_chunks(timestamps: list, chunk_frames: int, overlap: int) -> list:
    if overlap >= chunk_frames:
        raise ValueError("overlap must be smaller than chunk_frames")
    stride = chunk_frames - overlap
    chunks: list[list] = []
    start = 0
    while start < len(timestamps):
        end = min(start + chunk_frames, len(timestamps))
        chunk = timestamps[start:end]
        if len(chunk) < overlap + 1 and chunks:
            break
        chunks.append(chunk)
        start += stride
    return chunks