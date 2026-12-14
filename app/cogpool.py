import asyncio
from collections import OrderedDict

from .geotiff import CogFile
from .httprange import open_reader


class ReaderPool:
    """LRU+TTL cache of open COGs: opening a remote COG costs a few byte-range
    reads (TIFF headers + overview layouts), so cache Readers, not tiles."""

    def __init__(self, maxsize: int, ttl: float, max_concurrent_reads: int):
        self._maxsize = maxsize
        self._ttl = ttl
        self._items: OrderedDict[str, tuple[float, CogFile, object]] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}
        self._sem = asyncio.Semaphore(max_concurrent_reads)

    async def get(self, url: str) -> CogFile:
        loop = asyncio.get_running_loop()
        lock = self._locks.setdefault(url, asyncio.Lock())
        async with lock:
            item = self._items.get(url)
            if item and loop.time() - item[0] < self._ttl and not self._stale(item[2]):
                self._items.move_to_end(url)
                return item[1]
            if item:
                self._close(item[1])
                del self._items[url]
            reader = open_reader(url)
            try:
                cog = await asyncio.to_thread(CogFile, reader)
            except BaseException:
                reader.close()
                raise
            self._items[url] = (loop.time(), cog, reader)
            while len(self._items) > self._maxsize:
                old_url, (_, oldest, _) = self._items.popitem(last=False)
                self._close(oldest)
                self._drop_lock(old_url)
            return cog

    async def render(self, cog: CogFile, z: int, x: int, y: int, size: int,
                     bidx=None, rescale=None, blackmax=None):
        from . import tiles
        async with self._sem:
            return await asyncio.to_thread(tiles.render_tile, cog, z, x, y, size, bidx, rescale, blackmax)

    def is_stale(self, url: str) -> bool:
        item = self._items.get(url)
        return bool(item) and self._stale(item[2])

    def invalidate(self, url: str):
        """Drop the reader of a COG whose file was replaced: its header,
        index slices and decoded blocks all belong to the previous version."""
        item = self._items.pop(url, None)
        if item:
            self._close(item[1])
        self._drop_lock(url)

    def clear(self):
        for _, cog, _ in self._items.values():
            self._close(cog)
        self._items.clear()
        self._locks.clear()

    def _drop_lock(self, url: str):
        lock = self._locks.get(url)
        if lock is not None and not lock.locked():
            del self._locks[url]

    @staticmethod
    def _stale(reader) -> bool:
        changed = getattr(reader, "changed", None)  # seul LocalReader l'a
        return bool(changed and changed())

    @staticmethod
    def _close(cog: CogFile):
        try:
            cog.close()
        except Exception:
            pass