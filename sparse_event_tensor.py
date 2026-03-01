import numpy as np
import re
import json
import os
import struct
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional


#  Column compression: RLE + Delta
def rle_encode(arr: np.ndarray):
    if len(arr) == 0:
        return np.array([], dtype=arr.dtype), np.array([], dtype=np.int64)
    changes = np.concatenate([[True], arr[1:] != arr[:-1]])
    indices = np.where(changes)[0]
    values = arr[indices]
    counts = np.diff(indices, append=len(arr))
    return values, counts.astype(np.int64)


def rle_decode(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=values.dtype)
    return np.repeat(values, counts)


def delta_encode(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1:
        return arr.copy()
    deltas = np.empty_like(arr)
    deltas[0] = arr[0]
    deltas[1:] = arr[1:] - arr[:-1]
    return deltas


def delta_decode(deltas: np.ndarray) -> np.ndarray:
    if len(deltas) == 0:
        return deltas.copy()
    return np.cumsum(deltas)


#  Bloom Filter
class BloomFilter:
    def __init__(self, size: int = 2048, num_hashes: int = 5):
        self.size = size
        self.num_hashes = num_hashes
        self._bits = bytearray(size)

    def _hashes(self, channel: int, value: int):
        key = f"{channel}:{value}".encode()
        positions = []
        for i in range(self.num_hashes):
            h = hashlib.md5(key + i.to_bytes(2, "little")).digest()
            pos = int.from_bytes(h[:4], "little") % (self.size * 8)
            positions.append(pos)
        return positions

    def add(self, channel: int, value: int):
        for pos in self._hashes(channel, value):
            self._bits[pos // 8] |= (1 << (pos % 8))

    def might_contain(self, channel: int, value: int) -> bool:
        for pos in self._hashes(channel, value):
            if not (self._bits[pos // 8] & (1 << (pos % 8))):
                return False
        return True

    def to_bytes(self) -> bytes:
        return struct.pack("<II", self.size, self.num_hashes) + bytes(self._bits)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        size, num_hashes = struct.unpack("<II", data[:8])
        bf = cls(size=size, num_hashes=num_hashes)
        bf._bits = bytearray(data[8:])
        return bf


class Tokenizer:
    __slots__ = ("tokens", "inverse_tokens", "_next_id", "_pattern")

    def __init__(self, tokens: dict = None):
        self.tokens = dict(tokens or {})
        self.inverse_tokens = {v: k for k, v in self.tokens.items()}
        self._next_id = max(self.tokens.values()) + 1 if self.tokens else 0
        self._pattern = None

    def register(self, name: str, token_id: int = None) -> int:
        if name in self.tokens:
            return self.tokens[name]
        if token_id is None:
            token_id = self._next_id
            self._next_id += 1
        else:
            self._next_id = max(self._next_id, token_id + 1)
        if token_id in self.inverse_tokens:
            raise ValueError(f"ID {token_id} already assigned to '{self.inverse_tokens[token_id]}'")
        self.tokens[name] = token_id
        self.inverse_tokens[token_id] = name
        self._pattern = None
        return token_id

    def register_many(self, names: list, start_id: int = None) -> dict:
        return {n: self.register(n, None if start_id is None else start_id + i)
                for i, n in enumerate(names)}

    def encode_one(self, text: str) -> int:
        if text in self.tokens:
            return self.tokens[text]
        raise KeyError(f"Unknown token: {text!r}")

    def decode_one(self, tid: int) -> str:
        if tid in self.inverse_tokens:
            return self.inverse_tokens[tid]
        raise KeyError(f"Unknown ID: {tid}")

    def encode(self, text: str) -> list:
        if not self.tokens:
            return []
        if self._pattern is None:
            keys = sorted(self.tokens, key=len, reverse=True)
            self._pattern = "(" + "|".join(re.escape(k) for k in keys) + ")"
        return [self.tokens[p] for p in re.split(self._pattern, text) if p in self.tokens]

    def to_dict(self) -> dict:
        return dict(self.tokens)

    def __len__(self):
        return len(self.tokens)

    def __repr__(self):
        return f"Tokenizer({len(self.tokens)} tokens)"



# COO buffer
class _COOBuffer:
    __slots__ = ("slots", "chans", "vals", "dtype")

    def __init__(self, dtype):
        self.slots: list = []
        self.chans: list = []
        self.vals: list = []
        self.dtype = dtype

    def append(self, slot: int, chan: int, val):
        self.slots.append(slot)
        self.chans.append(chan)
        self.vals.append(val)

    def __len__(self):
        return len(self.slots)



# CSR index
class _CSRIndex:
    __slots__ = ("indptr", "chans", "vals", "n_cols", "dtype")

    def __init__(self, indptr: np.ndarray, chans: np.ndarray,
                 vals: np.ndarray, n_cols: int, dtype):
        self.indptr = indptr   # (width + 1,) int64
        self.chans = chans     # (nnz,) int64
        self.vals = vals       # (nnz,) dtype
        self.n_cols = n_cols
        self.dtype = dtype

    @property
    def nnz(self):
        return len(self.vals)

    def query_slots(self, start: int, end: int):
        """Return (slots, chans, vals) for [start, end] inclusive."""
        i0 = int(self.indptr[start])
        i1 = int(self.indptr[end + 1])
        if i0 == i1:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=self.dtype)
        ch = self.chans[i0:i1]
        va = self.vals[i0:i1]
        # Vectorized slot reconstruction
        sub = self.indptr[start: end + 2]
        counts = sub[1:] - sub[:-1]
        active = np.nonzero(counts)[0]
        slots = np.repeat(active + start, counts[active])
        return slots, ch, va

    def query_slot(self, slot: int):
        i0 = int(self.indptr[slot])
        i1 = int(self.indptr[slot + 1])
        return self.chans[i0:i1], self.vals[i0:i1]

    def has_slot(self, slot: int) -> bool:
        return int(self.indptr[slot + 1]) > int(self.indptr[slot])

    def occupied_mask(self) -> np.ndarray:
        return (self.indptr[1:] - self.indptr[:-1]) > 0

    @staticmethod
    def from_coo(slots, chans, vals, width, n_cols, dtype):
        if not slots:
            return _CSRIndex(
                np.zeros(width + 1, dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=dtype), n_cols, dtype)
        src = np.array(slots, dtype=np.int64)
        ch = np.array(chans, dtype=np.int64)
        va = np.array(vals, dtype=dtype)
        perm = np.argsort(src, kind="stable")
        src_sorted = src[perm]
        indptr = np.zeros(width + 1, dtype=np.int64)
        unique, counts = np.unique(src_sorted, return_counts=True)
        indptr[unique + 1] = counts
        indptr = np.cumsum(indptr)
        return _CSRIndex(indptr, ch[perm], va[perm], n_cols, dtype)



#  Tag index
class TagIndex:
    def __init__(self):
        self._index: dict = {}

    def build(self, csr: _CSRIndex, width: int):
        self._index.clear()
        if csr.nnz == 0:
            return
        counts = csr.indptr[1:] - csr.indptr[:-1]
        active = np.nonzero(counts)[0]
        slots = np.repeat(active, counts[active])
        for i in range(csr.nnz):
            ch = int(csr.chans[i])
            val = int(csr.vals[i])
            slot = int(slots[i])
            self._index.setdefault(ch, {}).setdefault(val, []).append(slot)
        for ch in self._index:
            for val in self._index[ch]:
                self._index[ch][val] = np.array(sorted(self._index[ch][val]), dtype=np.int64)

    def filter_slots(self, filters: dict) -> np.ndarray:
        sets = []
        for ch, val in filters.items():
            s = self._index.get(ch, {}).get(val, np.array([], dtype=np.int64))
            if len(s) == 0:
                return np.array([], dtype=np.int64)
            sets.append(set(s.tolist()))
        result = sets[0]
        for s in sets[1:]:
            result &= s
            if not result:
                return np.array([], dtype=np.int64)
        return np.array(sorted(result), dtype=np.int64)



#  Shard
class Shard:
    __slots__ = ("shard_id", "width", "cat_csr", "num_csr", "tag_index",
                 "bloom", "_cat_coo", "_num_coo", "compiled")

    def __init__(self, shard_id: int, width: int, n_cat: int, n_num: int):
        self.shard_id = shard_id
        self.width = width
        self._cat_coo = _COOBuffer(np.int64)
        self._num_coo = _COOBuffer(np.float64)
        self.cat_csr: Optional[_CSRIndex] = None
        self.num_csr: Optional[_CSRIndex] = None
        self.tag_index = TagIndex()
        self.bloom: Optional[BloomFilter] = None
        self.compiled = False

    def insert(self, local_slot, cat_entries=None, num_entries=None):
        if cat_entries:
            for ch, val in cat_entries:
                self._cat_coo.append(local_slot, ch, val)
        if num_entries:
            for ch, val in num_entries:
                self._num_coo.append(local_slot, ch, val)
        self.compiled = False

    def compile(self, n_cat, n_num):
        self.cat_csr = _CSRIndex.from_coo(
            self._cat_coo.slots, self._cat_coo.chans, self._cat_coo.vals,
            self.width, n_cat, np.int64)
        self.num_csr = _CSRIndex.from_coo(
            self._num_coo.slots, self._num_coo.chans, self._num_coo.vals,
            self.width, n_num, np.float64)
        self.tag_index.build(self.cat_csr, self.width)
        self._build_bloom()
        self.compiled = True

    def _build_bloom(self):
        size = max(256, self.cat_csr.nnz * 2)
        self.bloom = BloomFilter(size=size, num_hashes=5)
        for i in range(self.cat_csr.nnz):
            self.bloom.add(int(self.cat_csr.chans[i]), int(self.cat_csr.vals[i]))

    def occupied_mask(self) -> np.ndarray:
        return self.cat_csr.occupied_mask() | self.num_csr.occupied_mask()

    @property
    def num_events(self):
        return int(self.occupied_mask().sum()) if self.compiled else 0

    @property
    def nnz_cat(self):
        return self.cat_csr.nnz if self.compiled else len(self._cat_coo)

    @property
    def nnz_num(self):
        return self.num_csr.nnz if self.compiled else len(self._num_coo)


class WAL:
    def __init__(self, path=None):
        self.path = path
        self._fd = None
        if path:
            self._fd = open(path, "a")

    def append(self, global_slot, cat=None, num=None):
        if self._fd is None:
            return
        self._fd.write(json.dumps({"s": global_slot, "c": cat, "n": num}, separators=(",", ":")) + "\n")
        self._fd.flush()

    def replay(self):
        if not self.path or not os.path.exists(self.path):
            return
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                yield entry["s"], entry.get("c"), entry.get("n")

    def truncate(self):
        if self._fd:
            self._fd.close()
        if self.path and os.path.exists(self.path):
            open(self.path, "w").close()
        if self.path:
            self._fd = open(self.path, "a")

    def close(self):
        if self._fd:
            self._fd.close()
            self._fd = None


#  SparseTensor
class SparseTensor:
    def __init__(self, tokenizer=None, cat_channels=None, num_channels=None,
                 shard_width=86400, origin=None, resolution=None, wal_path=None):
        self.tokenizer = tokenizer or Tokenizer()
        self.cat_channels = list(cat_channels or [])
        self.num_channels = list(num_channels or [])
        self.cat_index = {n: i for i, n in enumerate(self.cat_channels)}
        self.num_index = {n: i for i, n in enumerate(self.num_channels)}
        self.shard_width = shard_width
        self.origin = origin
        self.resolution = resolution or timedelta(seconds=1)
        self.wal = WAL(wal_path)
        self._shards: dict[int, Shard] = {}

    def dt_to_global(self, dt):
        if self.origin is None:
            raise ValueError("No origin set")
        return int((dt - self.origin) / self.resolution)

    def global_to_dt(self, slot):
        if self.origin is None:
            raise ValueError("No origin set")
        return self.origin + self.resolution * slot

    def _route(self, global_slot):
        return global_slot // self.shard_width, global_slot % self.shard_width

    def _get_shard(self, shard_id):
        if shard_id not in self._shards:
            self._shards[shard_id] = Shard(shard_id, self.shard_width,
                                           len(self.cat_channels), len(self.num_channels))
        return self._shards[shard_id]

    # Insert
    def insert(self, global_slot, cat=None, num=None, write_wal=True):
        if global_slot < 0:
            raise ValueError(f"Slot {global_slot} < 0")

        sid, local = self._route(global_slot)

        if write_wal:
            self.wal.append(global_slot, cat, num)

        shard = self._get_shard(sid)

        cat_e = [(self.cat_index[ch], self.tokenizer.encode_one(v))
                for ch, v in (cat or {}).items()]
        num_e = [(self.num_index[ch], float(v))
                for ch, v in (num or {}).items()]

        shard.insert(local, cat_e or None, num_e or None)


    def insert_at(self, dt, cat=None, num=None):
        self.insert(self.dt_to_global(dt), cat=cat, num=num)

    def insert_batch(self, slots, cats=None, nums=None):
        cats = cats or [None] * len(slots)
        nums = nums or [None] * len(slots)
        for s, c, n in zip(slots, cats, nums):
            self.insert(s, cat=c, num=n)

    # Compile
    def compile(self, shard_id=None):
        targets = [shard_id] if shard_id is not None else list(self._shards.keys())
        for sid in targets:
            shard = self._shards.get(sid)
            if shard and not shard.compiled:
                shard.compile(len(self.cat_channels), len(self.num_channels))
        self.wal.truncate()

    def _ensure_compiled(self):
        for shard in self._shards.values():
            if not shard.compiled:
                shard.compile(len(self.cat_channels), len(self.num_channels))

    # Query
    def query(self, start, end, decode=True, where=None):
        self._ensure_compiled()
        tag_filter = None
        if where:
            tag_filter = {self.cat_index[ch]: self.tokenizer.encode_one(v)
                          for ch, v in where.items()}
        results = []
        for sid, shard in self._shards.items():
            if not shard.compiled:
                continue
            gs = sid * self.shard_width
            ge = gs + shard.width - 1
            if ge < start or gs > end:
                continue
            s0 = max(0, start - gs)
            s1 = min(shard.width - 1, end - gs)
            offset = gs

            if tag_filter:
                if shard.bloom and any(not shard.bloom.might_contain(ch, val)
                                       for ch, val in tag_filter.items()):
                    continue
                candidates = shard.tag_index.filter_slots(tag_filter)
                if len(candidates) == 0:
                    continue
                candidates = candidates[(candidates >= s0) & (candidates <= s1)]
                for local in candidates.tolist():
                    entry = self._decode_slot(shard, local, offset, decode)
                    if entry:
                        results.append(entry)
            else:
                results.extend(self._query_shard_range(shard, s0, s1, offset, decode))
        results.sort(key=lambda e: e["slot"])
        return results

    def _query_shard_range(self, shard, s0, s1, offset, decode):
        slot_data = {}
        if shard.cat_csr.nnz > 0:
            slots, chs, vals = shard.cat_csr.query_slots(s0, s1)
            for s, c, v in zip(slots.tolist(), chs.tolist(), vals.tolist()):
                gs = s + offset
                if gs not in slot_data:
                    slot_data[gs] = {"slot": gs}
                ch_name = self.cat_channels[c]
                if decode:
                    slot_data[gs][ch_name] = self.tokenizer.decode_one(v)
                    slot_data[gs][f"_tok_{ch_name}"] = v
                else:
                    slot_data[gs][ch_name] = v
        if shard.num_csr.nnz > 0:
            slots, chs, vals = shard.num_csr.query_slots(s0, s1)
            for s, c, v in zip(slots.tolist(), chs.tolist(), vals.tolist()):
                gs = s + offset
                if gs not in slot_data:
                    slot_data[gs] = {"slot": gs}
                slot_data[gs][self.num_channels[c]] = v
        return list(slot_data.values())

    def _decode_slot(self, shard, local, offset, decode):
        gs = local + offset
        entry = {"slot": gs}
        cc, cv = shard.cat_csr.query_slot(local)
        for c, v in zip(cc.tolist(), cv.tolist()):
            ch = self.cat_channels[c]
            if decode:
                entry[ch] = self.tokenizer.decode_one(v)
                entry[f"_tok_{ch}"] = v
            else:
                entry[ch] = v
        nc, nv = shard.num_csr.query_slot(local)
        for c, v in zip(nc.tolist(), nv.tolist()):
            entry[self.num_channels[c]] = v
        return entry if len(entry) > 1 else {}

    def query_range(self, start_dt, end_dt, decode=True, where=None):
        return self.query(self.dt_to_global(start_dt), self.dt_to_global(end_dt),
                          decode=decode, where=where)

    def query_tensors(self, start, end):
        """Raw numpy arrays: (cat_slots, cat_chs, cat_vals, num_slots, num_chs, num_vals)."""
        self._ensure_compiled()
        cat_parts, num_parts = [], []
        for sid, shard in self._shards.items():
            if not shard.compiled:
                continue
            gs = sid * self.shard_width
            ge = gs + shard.width - 1
            if ge < start or gs > end:
                continue
            s0, s1 = max(0, start - gs), min(shard.width - 1, end - gs)
            cs, cc, cv = shard.cat_csr.query_slots(s0, s1)
            if len(cs):
                cat_parts.append((cs + gs, cc, cv))
            ns, nc, nv = shard.num_csr.query_slots(s0, s1)
            if len(ns):
                num_parts.append((ns + gs, nc, nv))

        def merge(parts, vdtype):
            if not parts:
                return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=vdtype)
            return (np.concatenate([p[0] for p in parts]),
                    np.concatenate([p[1] for p in parts]),
                    np.concatenate([p[2] for p in parts]))
        return (*merge(cat_parts, np.int64), *merge(num_parts, np.float64))

    def query_slot_raw(self, slot):
        self._ensure_compiled()
        sid, local = self._route(slot)
        shard = self._shards.get(sid)
        if not shard or not shard.compiled:
            return (np.array([], dtype=np.int64), np.array([], dtype=np.int64),
                    np.array([], dtype=np.int64), np.array([], dtype=np.float64))
        return (*shard.cat_csr.query_slot(local), *shard.num_csr.query_slot(local))

    # Aggregation
    def count_in_range(self, start, end):
        self._ensure_compiled()
        total = 0
        for sid, shard in self._shards.items():
            if not shard.compiled:
                continue
            gs = sid * self.shard_width
            ge = gs + shard.width - 1
            if ge < start or gs > end:
                continue
            s0 = max(0, start - gs)
            s1 = min(shard.width - 1, end - gs)
            cc = shard.cat_csr.indptr[s0+1:s1+2] - shard.cat_csr.indptr[s0:s1+1]
            nc = shard.num_csr.indptr[s0+1:s1+2] - shard.num_csr.indptr[s0:s1+1]
            total += int(((cc > 0) | (nc > 0)).sum())
        return total

    def density_in_range(self, start, end):
        span = end - start + 1
        return self.count_in_range(start, end) / span if span > 0 else 0.0

    # Retention
    def drop_shard(self, shard_id):
        self._shards.pop(shard_id, None)

    def drop_before(self, dt):
        cutoff = self.dt_to_global(dt) // self.shard_width
        for sid in [s for s in self._shards if s < cutoff]:
            del self._shards[sid]

    def retention(self, max_age):
        if not self._shards:
            return
        latest = max(self._shards)
        latest_end = self.global_to_dt((latest + 1) * self.shard_width)
        self.drop_before(latest_end - max_age)

    # Rollup
    def rollup(self, shard_id, factor=60):
        shard = self._shards.get(shard_id)
        if not shard or not shard.compiled:
            return None
        new_width = (self.shard_width + factor - 1) // factor
        rolled = Shard(shard_id, new_width, len(self.cat_channels), len(self.num_channels))
        for ns in range(new_width):
            s0, s1 = ns * factor, min(ns * factor + factor - 1, self.shard_width - 1)
            cat_e, num_e = [], []
            if shard.cat_csr.nnz > 0:
                _, chs, vals = shard.cat_csr.query_slots(s0, s1)
                if len(chs) > 0:
                    for ci in range(len(self.cat_channels)):
                        m = chs == ci
                        if m.any():
                            uv, uc = np.unique(vals[m], return_counts=True)
                            cat_e.append((ci, int(uv[uc.argmax()])))
            if shard.num_csr.nnz > 0:
                _, chs, vals = shard.num_csr.query_slots(s0, s1)
                if len(chs) > 0:
                    for ci in range(len(self.num_channels)):
                        m = chs == ci
                        if m.any():
                            num_e.append((ci, float(vals[m].mean())))
            if cat_e or num_e:
                rolled.insert(ns, cat_e or None, num_e or None)
        rolled.compile(len(self.cat_channels), len(self.num_channels))
        return rolled

    # Compaction
    def compact(self, shard_ids: list):
        existing = sorted(sid for sid in shard_ids if sid in self._shards)
        if len(existing) <= 1:
            return
        self._ensure_compiled()
        new_id = existing[0]
        n_cat, n_num = len(self.cat_channels), len(self.num_channels)
        new_width = self.shard_width * len(existing)
        merged = Shard(new_id, new_width, n_cat, n_num)
        for i, sid in enumerate(existing):
            shard = self._shards[sid]
            slot_offset = i * self.shard_width
            for csr, coo in [(shard.cat_csr, merged._cat_coo), (shard.num_csr, merged._num_coo)]:
                if csr.nnz > 0:
                    counts = csr.indptr[1:] - csr.indptr[:-1]
                    active = np.nonzero(counts)[0]
                    slots = np.repeat(active, counts[active])
                    for j in range(csr.nnz):
                        coo.append(int(slots[j]) + slot_offset,
                                   int(csr.chans[j]), csr.vals[j])
        merged.compile(n_cat, n_num)
        for sid in existing:
            del self._shards[sid]
        self._shards[new_id] = merged

    # Save / Load
    def save(self, directory, compress=False):
        self._ensure_compiled()
        Path(directory).mkdir(parents=True, exist_ok=True)
        meta = {
            "cat_channels": self.cat_channels, "num_channels": self.num_channels,
            "shard_width": self.shard_width,
            "origin": self.origin.isoformat() if self.origin else None,
            "resolution_sec": self.resolution.total_seconds(),
            "vocab": self.tokenizer.to_dict(),
            "shard_ids": sorted(self._shards.keys()),
            "compressed": compress,
            "shard_widths": {str(sid): s.width for sid, s in self._shards.items()},
        }
        (Path(directory) / "meta.json").write_text(json.dumps(meta, indent=2))
        for sid, shard in self._shards.items():
            arrays = {}
            if compress:
                arrays["cat_indptr"] = delta_encode(shard.cat_csr.indptr)
                if shard.cat_csr.nnz > 0:
                    v, c = rle_encode(shard.cat_csr.chans)
                    arrays["cat_chans_rle_v"], arrays["cat_chans_rle_c"] = v, c
                    v, c = rle_encode(shard.cat_csr.vals)
                    arrays["cat_vals_rle_v"], arrays["cat_vals_rle_c"] = v, c
                else:
                    for k in ("cat_chans_rle_v", "cat_chans_rle_c", "cat_vals_rle_v", "cat_vals_rle_c"):
                        arrays[k] = np.array([], dtype=np.int64)
                arrays["num_indptr"] = delta_encode(shard.num_csr.indptr)
                if shard.num_csr.nnz > 0:
                    v, c = rle_encode(shard.num_csr.chans)
                    arrays["num_chans_rle_v"], arrays["num_chans_rle_c"] = v, c
                else:
                    arrays["num_chans_rle_v"] = np.array([], dtype=np.int64)
                    arrays["num_chans_rle_c"] = np.array([], dtype=np.int64)
                arrays["num_vals"] = shard.num_csr.vals
            else:
                arrays = {
                    "cat_indptr": shard.cat_csr.indptr, "cat_chans": shard.cat_csr.chans,
                    "cat_vals": shard.cat_csr.vals, "num_indptr": shard.num_csr.indptr,
                    "num_chans": shard.num_csr.chans, "num_vals": shard.num_csr.vals,
                }
            if shard.bloom:
                arrays["bloom"] = np.frombuffer(shard.bloom.to_bytes(), dtype=np.uint8).copy()
            np.savez_compressed(str(Path(directory) / f"shard_{sid}.npz"), **arrays)

    @classmethod
    def load(cls, directory):
        meta = json.loads((Path(directory) / "meta.json").read_text())
        compressed = meta.get("compressed", False)
        shard_widths = meta.get("shard_widths", {})
        obj = cls(tokenizer=Tokenizer(meta["vocab"]), cat_channels=meta["cat_channels"],
                  num_channels=meta["num_channels"], shard_width=meta["shard_width"],
                  origin=datetime.fromisoformat(meta["origin"]) if meta["origin"] else None,
                  resolution=timedelta(seconds=meta["resolution_sec"]))
        for sid in meta["shard_ids"]:
            d = np.load(str(Path(directory) / f"shard_{sid}.npz"), allow_pickle=False)
            width = shard_widths.get(str(sid), obj.shard_width)
            shard = Shard(sid, width, len(obj.cat_channels), len(obj.num_channels))
            if compressed:
                cat_indptr = delta_decode(d["cat_indptr"])
                cat_chans = rle_decode(d["cat_chans_rle_v"], d["cat_chans_rle_c"]) if len(d["cat_chans_rle_v"]) > 0 else np.array([], dtype=np.int64)
                cat_vals = rle_decode(d["cat_vals_rle_v"], d["cat_vals_rle_c"]) if len(d["cat_vals_rle_v"]) > 0 else np.array([], dtype=np.int64)
                num_indptr = delta_decode(d["num_indptr"])
                num_chans = rle_decode(d["num_chans_rle_v"], d["num_chans_rle_c"]) if len(d["num_chans_rle_v"]) > 0 else np.array([], dtype=np.int64)
                num_vals = d["num_vals"]
            else:
                cat_indptr, cat_chans, cat_vals = d["cat_indptr"], d["cat_chans"], d["cat_vals"]
                num_indptr, num_chans, num_vals = d["num_indptr"], d["num_chans"], d["num_vals"]
            shard.cat_csr = _CSRIndex(cat_indptr, cat_chans, cat_vals, len(obj.cat_channels), np.int64)
            shard.num_csr = _CSRIndex(num_indptr, num_chans, num_vals, len(obj.num_channels), np.float64)
            shard.tag_index.build(shard.cat_csr, width)
            if "bloom" in d:
                shard.bloom = BloomFilter.from_bytes(bytes(d["bloom"].tobytes()))
            else:
                shard._build_bloom()
            shard.compiled = True
            # Rebuild COO for further inserts
            for csr, coo in [(shard.cat_csr, shard._cat_coo), (shard.num_csr, shard._num_coo)]:
                if csr.nnz > 0:
                    counts = csr.indptr[1:] - csr.indptr[:-1]
                    active = np.nonzero(counts)[0]
                    slots = np.repeat(active, counts[active])
                    coo.slots = slots.tolist()
                    coo.chans = csr.chans.tolist()
                    coo.vals = csr.vals.tolist()
            obj._shards[sid] = shard
        return obj

    def recover(self):
        count = 0
        for gs, cat, num in self.wal.replay():
            self.insert(gs, cat=cat, num=num, write_wal=False)
            count += 1
        if count:
            self.compile()


    def export_json(self, path="events.json"):
        self._ensure_compiled()
        all_events = []
        for sid in sorted(self._shards):
            shard = self._shards[sid]
            offset = sid * self.shard_width
            for local in np.nonzero(shard.occupied_mask())[0].tolist():
                entry = self._decode_slot(shard, local, offset, True)
                if entry:
                    if self.origin:
                        entry["ts"] = self.global_to_dt(entry["slot"]).isoformat()
                    all_events.append(entry)
        te = sum(s.num_events for s in self._shards.values())
        ts = sum(s.width for s in self._shards.values())
        payload = {
            "meta": {"shard_width": self.shard_width, "num_shards": len(self._shards),
                     "origin": self.origin.isoformat() if self.origin else None,
                     "resolution_sec": self.resolution.total_seconds(),
                     "channels_cat": self.cat_channels, "channels_num": self.num_channels,
                     "nnz_cat": sum(s.nnz_cat for s in self._shards.values()),
                     "nnz_num": sum(s.nnz_num for s in self._shards.values()),
                     "num_events": te, "density": te / ts if ts else 0},
            "vocab": self.tokenizer.to_dict(), "events": all_events,
        }
        Path(path).write_text(json.dumps(payload, indent=2, default=str))
        return payload

    @property
    def num_events(self):
        return sum(s.num_events for s in self._shards.values() if s.compiled)
    @property
    def num_shards(self):
        return len(self._shards)
    @property
    def shard_ids(self):
        return sorted(self._shards.keys())

    def __contains__(self, global_slot):
        sid, local = self._route(global_slot)
        shard = self._shards.get(sid)
        if not shard or not shard.compiled:
            return False
        return shard.cat_csr.has_slot(local) or shard.num_csr.has_slot(local)

    def __len__(self):
        return self.num_events

    def __repr__(self):
        return f"SparseTensor(shards={self.num_shards}, events={self.num_events})"

    def summary(self):
        self._ensure_compiled()
        lines = [f"SparseTensor", f"  shard_width:  {self.shard_width}",
                 f"  shards:       {self.num_shards} ({self.shard_ids})",
                 f"  cat_channels: {self.cat_channels}", f"  num_channels: {self.num_channels}",
                 f"  total events: {self.num_events}", f"  vocab:        {len(self.tokenizer)} tokens"]
        for sid in sorted(self._shards):
            s = self._shards[sid]
            lines.append(f"  shard {sid}: {s.num_events} events, nnz_cat={s.nnz_cat}, nnz_num={s.nnz_num}")
        return "\n".join(lines)



# Usage examples
if __name__ == "__main__":

    # Simulated telemetry
    tok = Tokenizer()
    tok.register_many(["ok", "warn", "fail", "sensorA", "sensorB", "sensorC"])

    origin = datetime(2026, 1, 1)

    db = SparseTensor(
        tokenizer=tok,
        cat_channels=["status", "sensor"],
        num_channels=["temperature", "pressure"],
        shard_width=86400,  # 1 day per shard
        origin=origin,
        resolution=timedelta(seconds=1),
        wal_path="demo.wal"
    )

    print("Ingesting 3 days of synthetic telemetry...")

    rng = np.random.default_rng(42)

    seconds_per_day = 86400
    total_days = 3

    for day in range(total_days):
        for sec in range(0, seconds_per_day, 5):  # every 5 seconds
            dt = origin + timedelta(days=day, seconds=sec)

            temp = 20 + rng.normal(0, 2)
            pressure = 1000 + rng.normal(0, 5)

            if temp > 24:
                status = "warn"
            elif temp > 27:
                status = "fail"
            else:
                status = "ok"

            sensor = rng.choice(["sensorA", "sensorB", "sensorC"])

            db.insert_at(
                dt,
                cat={"status": status, "sensor": sensor},
                num={"temperature": float(temp), "pressure": float(pressure)},
            )

    print("Compiling shards...")
    db.compile()

    print(db.summary())


    # Query with tag filtering
    print("\nQuery: All FAIL events from sensorA across 3 days")

    results = db.query_range(
        origin,
        origin + timedelta(days=3),
        where={"status": "fail", "sensor": "sensorA"}
    )

    print(f"Returned {len(results)} events")
    if results:
        print("Sample:", results[:3])


    print("\nExtracting raw tensors for entire range...")

    start = db.dt_to_global(origin)
    end = db.dt_to_global(origin + timedelta(days=3))

    cat_s, cat_c, cat_v, num_s, num_c, num_v = db.query_tensors(start, end)

    print("Tensor shapes:")
    print("  cat_slots:", cat_s.shape)
    print("  cat_vals :", cat_v.shape)
    print("  num_vals :", num_v.shape)


    # Rollup oldest shard, hourly aggregation
    print("\nRolling up shard 0 to hourly buckets...")

    rolled = db.rollup(0, factor=3600)
    if rolled:
        db._shards[0] = rolled

    print("After rollup:")
    print(db.summary())


    # Save / Load compressed
    print("\nSaving compressed snapshot...")
    db.save("demo_snapshot", compress=True)

    print("Loading snapshot...")
    db2 = SparseTensor.load("demo_snapshot")

    print("Loaded:")
    print(db2.summary())


    # Compaction - merge shards 1 and 2
    print("\nCompacting shards 1 and 2...")
    db2.compact([1, 2])

    print("After compaction:")
    print(db2.summary())


    # Retention policy - keep only last 1 Day
    print("\nApplying retention: keep last 1 day only...")
    db2.retention(timedelta(days=1))

    print("After retention:")
    print(db2.summary())


    # Export JSON
    print("\nExporting JSON snapshot...")
    payload = db2.export_json("demo_events.json")

    print("Exported:")
    print("  events:", payload["meta"]["num_events"])
    print("  density:", round(payload["meta"]["density"], 6))

    print("\n=== Demo Complete ===\n")
