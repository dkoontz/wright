"""One rank's contiguous eighth of an Engram table, in system RAM.

A store holds the rows of one Engram layer that one rank owns, as fixed 260-byte records: the row's 256
bias-7 FP8 bytes, then its f32 row scale. ``engram_table`` writes the records once, at load, into an
anonymous ``mmap`` mapped ``ACCESS_COPY``. The bytes are then the process's own anonymous memory: no
card memory, no pinned memory, no emulator allocation and no shared shmem segment that the host can
only reclaim by swapping.

The records are not page aligned, so a reader asks for a global table row by its number and gets a byte
offset into the store, never a row-aligned view.
"""

from __future__ import annotations

import mmap

import numpy as np

from resin_models_gaudi.deepseek_v41.weights import engram_table


class EngramStore:
    """One rank's contiguous eighth of an Engram layer's rows, in system RAM."""

    RECORD = 260  # 256 FP8 bytes + one f32 row scale
    FP8 = 256

    def __init__(
        self,
        mm: mmap.mmap | None,
        row0: int,
        rows: int,
        total: int | None = None,
    ) -> None:
        """Take an anonymous mapping of ``rows`` records as global rows ``row0 .. row0 + rows - 1`` of a
        table of ``total`` rows (``total`` defaults to the mapping's own last row). No mapping is an empty
        store, which a rank takes when the table has fewer rows than there are ranks."""
        self._mm = mm
        self.row0 = row0
        self.rows = rows
        self.total = row0 + rows if total is None else total
        self._a = (
            np.frombuffer(mm, np.uint8) if mm is not None else np.empty(0, np.uint8)
        )
        if not self._a.flags.c_contiguous or self._a.nbytes != self.RECORD * rows:
            raise ValueError(
                f"an Engram store of {rows} rows needs {self.RECORD * rows} contiguous bytes, "
                f"not {self._a.nbytes}"
            )

    @classmethod
    def create(
        cls,
        src,
        layer: int,
        rows: slice,
        nranks_hint: int | None = None,
    ) -> EngramStore:
        """This rank's rows of an Engram layer, converted by ``engram_table`` into a new anonymous mapping.

        ``nranks_hint``, when given, checks that ``rows`` really is one rank's shard of a table of
        ``total`` rows split that many ways; the shard itself comes from ``rows``."""
        total = int(src.info(f"layers.{layer}.engram.embed.weight")[1][0])
        n = rows.stop - rows.start
        if nranks_hint is not None:
            per = -(-total // nranks_hint)
            sizes = {max(0, min(per, total - r * per)) for r in range(nranks_hint)}
            if n not in sizes:
                raise ValueError(
                    f"{n} rows is no shard of {total} rows over {nranks_hint} ranks ({sorted(sizes)})"
                )
        if n <= 0:
            return cls(None, rows.start, 0, total)
        # `ACCESS_COPY`, not the default: an anonymous mapping with the default access is
        # MAP_SHARED, which Linux backs with shmem. 186 GiB of shmem across 8 ranks shows in
        # `Shmem:` and is not reclaimable except by swap, while private anonymous pages are
        # ordinary per-process memory. The write cost is the same either way, so take the
        # form that keeps the host's accounting clean.
        mm = mmap.mmap(-1, cls.RECORD * n, access=mmap.ACCESS_COPY)
        view = np.frombuffer(mm, np.uint8).reshape(n, cls.RECORD)
        for first, data, rs in engram_table(src, layer, rows):
            m = len(data)
            view[first : first + m, : cls.FP8] = data
            view[first : first + m, cls.FP8 :] = (
                np.ascontiguousarray(rs).view(np.uint8).reshape(m, 4)
            )
        del view  # the bytes stay in the mapping, and only one array holds them
        return cls(mm, rows.start, n, total)

    @property
    def nbytes(self) -> int:
        """the bytes the store holds"""
        return self.RECORD * self.rows

    @property
    def array(self) -> np.ndarray:
        """the store as one flat ``uint8`` array (what Rust receives as ``PyReadonlyArray1<u8>``)"""
        return self._a

    def row(self, index: int) -> memoryview | None:
        """Global row ``index`` as its 260 bytes, or ``None`` when the row is not in this shard."""
        offset = self._offset(index)
        if offset is None:
            return None
        return memoryview(self._a[offset : offset + self.RECORD])

    def copy_into(self, index: int, dest: memoryview) -> bool:
        """Copy global row ``index``'s record into ``dest``: ``False``, and nothing written, when the row is
        not in this shard."""
        offset = self._offset(index)
        if offset is None:
            return False
        if dest.nbytes < self.RECORD:
            raise ValueError(f"a record needs {self.RECORD} bytes, not {dest.nbytes}")
        dest[: self.RECORD] = self._a[offset : offset + self.RECORD]
        return True

    def _offset(self, index: int) -> int | None:
        """the byte offset of global row ``index``, or ``None`` when it is outside the table or this shard"""
        i = int(index)
        if i < 0 or i >= self.total or i < self.row0 or i >= self.row0 + self.rows:
            return None
        return self.RECORD * (i - self.row0)

    def close(self) -> None:
        """Release the mapping."""
        mm = self._mm
        if mm is None:
            return
        keep = self._a
        self._a = np.empty(0, np.uint8)  # drop this array's export of the mapping
        try:
            mm.close()
        except BufferError:  # a reader still holds a row view: keep the mapping with it
            self._a = keep
            return
        self._mm = None

    def __del__(self) -> None:
        self.close()
