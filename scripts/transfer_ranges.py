"""Verified range transfer for large archives on interruptible connections."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit


SEGMENT_BYTES = 16 * 1024 * 1024
CONTENT_RANGE = re.compile(rb"^Content-Range: bytes (\d+)-(\d+)/(\d+)\s*$", re.I | re.M)


def request_range(url, start, end, size, output, limiter, probe=False):
    if urlsplit(url).scheme != "https":
        raise ValueError("download URLs must use HTTPS")
    command = ["curl", "--silent", "--show-error", "--fail", "--location", "--max-redirs", "10",
               "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "35",
               "--speed-time", "70", "--speed-limit", "5000", "--range", f"{start}-{end}",
               "--max-filesize", str(end - start + 1), "--dump-header", "-", "--output", str(output)]
    if probe:
        command.extend(["--max-time", "70"])
    with limiter if limiter is not None else nullcontext():
        result = subprocess.run([*command, url], capture_output=True)
    matches = CONTENT_RANGE.findall(result.stdout)
    content_range = tuple(int(value) for value in matches[-1]) if matches else None
    received = output.stat().st_size if output.exists() else 0
    if content_range != (start, end, size) or not 0 < received <= end - start + 1:
        return 0
    return received


def retrieve_segment(url, size, start, end, directory, limiter):
    segment = directory / f"{start}_{end}.segment"
    response = segment.with_suffix(".response")
    expected = end - start + 1
    failures = 0
    while failures < 4:
        prefix = segment.stat().st_size if segment.exists() else 0
        if prefix == expected:
            return segment
        if prefix > expected:
            raise ValueError(f"Bad range size: {segment}")
        response.unlink(missing_ok=True)
        received = request_range(url, start + prefix, end, size, response, limiter)
        if received:
            with segment.open("ab") as sink, response.open("rb") as incoming:
                shutil.copyfileobj(incoming, sink, 1024 * 1024)
            failures = 0
        else:
            failures += 1
        response.unlink(missing_ok=True)
    return None


def segment_coordinates(prefix, total):
    start = prefix
    while start < total:
        stop = min((start // SEGMENT_BYTES + 1) * SEGMENT_BYTES, total)
        yield start, stop - 1
        start = stop


def download_ranges(item, target, prefix, verify, limiter, threads, *, recovery_rounds=1):
    """Use the retained sequential prefix and only fetch the missing parts."""
    size = item["bytes"]
    prefix_size = prefix.stat().st_size if prefix.exists() else 0
    ranges_dir = target.with_name(target.name + ".part.ranges")
    ranges_dir.mkdir(exist_ok=True)
    parts = list(segment_coordinates(prefix_size, size))
    segments = [ranges_dir / f"{start}_{end}.segment" for start, end in parts]
    todo = []
    for (start, end), segment in zip(parts, segments):
        received = segment.stat().st_size if segment.is_file() else 0
        if received > end - start + 1:
            raise ValueError(f"Bad range size: {segment}")
        if received != end - start + 1:
            todo.append((start, end))

    if todo:
        probe = ranges_dir / "probe.bin"
        urls = [item["url"], *item.get("alternatives", [])]
        available = None
        for url in urls:
            probe.unlink(missing_ok=True)
            start = todo[0][0]
            if request_range(url, start, start, size, probe, limiter, probe=True) == 1:
                available = url
                break
        probe.unlink(missing_ok=True)
        if available is None:
            return None, None

        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _ in range(recovery_rounds + 1):
                jobs = {coordinate: pool.submit(retrieve_segment, available, size, *coordinate, ranges_dir, limiter)
                        for coordinate in todo}
                todo = [coordinate for coordinate, task in jobs.items() if task.result() is None]
                if not todo:
                    break
        if todo:
            return None, "An upstream range stalled repeatedly. Partial segments preserved for retry"

    merged = target.with_name(target.name + ".merge")
    with merged.open("wb") as assembled:
        for path in ([prefix] if prefix_size else []) + segments:
            with path.open("rb") as block:
                shutil.copyfileobj(block, assembled, 8 * 1024 * 1024)
    checksum = verify(merged, item)
    if not checksum:
        merged.unlink()
        return None, "Assembled archive fails the published size or checksum"
    merged.replace(target)
    prefix.unlink(missing_ok=True)
    for segment in segments:
        segment.unlink()
        segment.with_suffix(".response").unlink(missing_ok=True)
    if not any(ranges_dir.iterdir()):
        ranges_dir.rmdir()
    return checksum, None
