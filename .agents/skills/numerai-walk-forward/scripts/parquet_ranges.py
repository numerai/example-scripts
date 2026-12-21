"""Read Classic data over HTTPS with the hosted Python and locked PyArrow.

Import this module in the trainer. read_features returns the catalog dict,
and TrainingFile.read_group returns a PyArrow table. Catch RefreshURL before
its parent DownloadError to renew a URL via MCP. Fix invalid column selections
on ValueError. The caller owns caching and must keep signed URLs private.
"""

import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pyarrow.parquet as pq


class DownloadError(Exception):
    """Safe to display. Never include signed query parameters in errors."""


class RefreshURL(DownloadError):
    """Request a new URL for this file through MCP."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _fetch(url, start=None, stop=None, size=None):
    """Use half-open offsets internally. HTTP byte ranges have inclusive ends."""
    headers = {}
    if start is not None:
        if not 0 <= start < stop or (size is not None and stop > size):
            raise DownloadError("Invalid byte range. Check the Parquet metadata.")
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(3):
        try:
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname:
                raise ValueError
            if start is None and parts.path.endswith(".parquet"):
                raise DownloadError("Use TrainingFile for Parquet inputs.")
            request = Request(url, headers=headers)
            with build_opener(_NoRedirect()).open(request, timeout=60) as response:
                if start is None:
                    if response.status != 200:
                        raise DownloadError("Expected HTTP 200 for features.")
                    # A swapped URL must never load a multi-gigabyte training file.
                    data = response.read(8 * 1024**2 + 1)
                    if len(data) > 8 * 1024**2:
                        raise DownloadError(
                            "Features JSON exceeds 8 MiB. Check the filename."
                        )
                    return data, None
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(rf"bytes {start}-{stop - 1}/(\d+)", content_range)
                if response.status != 206 or not match:
                    raise DownloadError(
                        "Server ignored Range or returned the wrong interval."
                    )
                total = int(match[1])
                if total < stop or size is not None and size != total:
                    raise DownloadError(
                        "File size changed. Recheck the dataset version."
                    )
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise DownloadError("Incorrect range length. Retry this chunk.")
                return data, total
        except HTTPError as exc:
            exc.close()
            if exc.code in (400, 401, 403):
                raise RefreshURL(
                    f"HTTP {exc.code}. Request a fresh dataset URL."
                ) from None
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise DownloadError(
                    f"Dataset HTTP {exc.code}. Check the filename."
                ) from None
        except ValueError:
            raise RefreshURL("Expected an intact HTTPS dataset URL.") from None
        except (OSError, HTTPException):
            pass
        if attempt < 2:
            time.sleep(2**attempt)
    raise DownloadError("Download retries exhausted. Check network access and retry.")


def read_features(url):
    data, _ = _fetch(url)
    try:
        catalog = json.loads(data)
        if not catalog["feature_sets"]["small"]:
            raise ValueError
        return catalog
    except (KeyError, ValueError, TypeError):
        raise DownloadError(
            "Expected a features JSON file with feature_sets.small."
        ) from None


class _Reader(io.RawIOBase):
    """Give PyArrow a seekable view. Only metadata reads can fetch new ranges."""

    def __init__(self, size, blocks, fetch=None):
        self.size = size
        self.pos = 0
        self.blocks = blocks
        self.fetch = fetch

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("Invalid Parquet offset")
        self.pos = pos
        return pos

    def readinto(self, buffer):
        start = self.pos
        stop = min(start + len(buffer), self.size)
        if start >= stop:
            return 0
        for offset, block in self.blocks:
            if offset <= start and stop <= offset + len(block):
                data = block[start - offset : stop - offset]
                break
        else:
            if self.fetch is None:
                raise DownloadError(
                    "Requested bytes outside the selected Parquet columns."
                )
            data = self.fetch(start, stop)
            self.blocks.append((start, data))
        self.pos = stop
        buffer[: len(data)] = data
        return len(data)


def _intervals(group, columns):
    wanted = set(columns)
    if not wanted or len(wanted) != len(columns):
        raise ValueError("Supply distinct column names.")
    ranges = []
    for i in range(group.num_columns):
        col = group.column(i)
        if col.path_in_schema in wanted:
            wanted.remove(col.path_in_schema)
            start = (
                col.dictionary_page_offset
                if col.has_dictionary_page
                else col.data_page_offset
            )
            ranges.append((start, start + col.total_compressed_size))
    if wanted:
        raise ValueError(f"Unknown columns: {sorted(wanted)}")
    merged = []
    for start, stop in sorted(ranges):
        if merged and start - merged[-1][1] <= 65536:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


class TrainingFile:
    """Read selected columns from a flat Classic Parquet file, one row group at a time."""

    def __init__(self, url):
        self._url = url
        _, self.size = _fetch(url, 0, 1)
        self._footer = []
        with _Reader(self.size, self._footer, self._range) as reader:
            parquet = pq.ParquetFile(reader)
            self.metadata = parquet.metadata
            self.schema = parquet.schema_arrow

    def _range(self, start, stop):
        return _fetch(self._url, start, stop, self.size)[0]

    def read_group(self, index, columns):
        group = self.metadata.row_group(index)
        intervals = _intervals(group, columns)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {
                pool.submit(self._range, start, stop): start
                for start, stop in intervals
            }
            try:
                blocks = [
                    (pending[task], task.result()) for task in as_completed(pending)
                ]
            finally:
                for task in pending:
                    task.cancel()
        with _Reader(self.size, blocks + self._footer) as reader:
            parquet = pq.ParquetFile(reader, metadata=self.metadata)
            table = parquet.read_row_group(index, columns=columns)
        if table.num_rows != group.num_rows or table.column_names != list(columns):
            raise DownloadError("Decoded row group has unexpected rows or columns.")
        return table
