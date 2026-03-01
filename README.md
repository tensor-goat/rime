# Rime

Sparse time-indexed event storage. Thin crystalline structure on a slot axis.

NumPy backend. Events compile from an append-friendly format into a compressed columnar layout optimized for range queries, tag filtering, and other downstream extraction.

## Glossary

| Term | Stands for | What it means here |
|------|-----------|-------------------|
| **COO** | Coordinate format | Append-friendly sparse format. Each entry is a `(slot, channel, value)` triple stored in three flat lists. Fast to write, slow to query. Used during the insertion phase. |
| **CSR** | Compressed Sparse Row | Query-optimized sparse format. An `indptr` array maps each slot to a contiguous range of entries. O(1) to locate any slot's data. Built from COO during `compile()`. |
| **WAL** | Write-Ahead Log | Append-only file written before data enters memory. If the process crashes between inserts and compile, the WAL is replayed on recovery. Truncated after each successful compile. |
| **RLE** | Run-Length Encoding | Compression for repeated values. `[40, 40, 40, 41, 41]` becomes `values=[40, 41], counts=[3, 2]`. Applied to categorical channels where the same token repeats across many events. |
| **Shard** | — | A time-windowed partition of the data. Each shard owns its own CSR pair, tag index, and bloom filter. Old shards are immutable. New inserts only touch the active shard. |
| **Bloom filter** | — | Probabilistic bit array. Answers "is this tag value definitely NOT in this shard?" in O(1). No false negatives, rare false positives. Lets queries skip irrelevant shards without reading their index. |
| **Tag index** | — | Inverted index on categorical values. Maps `(channel, token) → sorted array of slots`. Intersects multiple filters for compound `WHERE` queries. |
| **Compaction** | — | Merging multiple small shards into one larger shard. Produces a single CSR with one `indptr`, reducing fan-out during queries. |
| **Rollup** | — | Downsampling a shard by a time factor. Collapses windows of slots into single summary slots: mode for categoricals, mean for numerics. |

## Architecture

```
insert()  →  WAL append  →  route to Shard COO buffer
                                    │
                                compile()
                                    │
                        ┌───────────┼───────────┐
                        ▼           ▼           ▼
                   CSR Index    Tag Index    Bloom Filter
                  (query O(1))  (WHERE O(1)) (shard skip)
```

Events live in two sparse tensors per shard, sharing a time axis:

| Tensor | dtype | Purpose | Example channels |
|--------|-------|---------|------------------|
| Categorical | int64 | Tokenized labels | type, source, level, camera_id |
| Numeric | float64 | Continuous values | score, duration, temperature |

All channels are optional per event. Missing fields cost zero storage.

### Design principles

| Concept | Implementation | Effect |
|---------|---------------|--------|
| Time sharding | `Shard` per time window | Old data immutable. Drop a day in O(1). |
| Indexed tags | `cat_channels` + inverted `TagIndex` | Compound `WHERE` filtering without full scan. |
| Unindexed fields | `num_channels` | Stored but not indexed. Retrieved with their parent event. |
| Columnar storage | CSR `indptr` + `chans` + `vals` | O(1) range lookup. Contiguous memory. |
| Durability | `WAL` | Crash recovery via replay. No data loss between compiles. |
| Aging | `retention()` / `drop_before()` | Drop entire shards by age. |
| Resolution reduction | `rollup()` | Downsample old shards to coarser time buckets. |
| Defragmentation | `compact()` | Merge adjacent shards into one. |
| Early pruning | `BloomFilter` per shard | Skip shards that can't match a tag query. |

## Quickstart

```python
from datetime import datetime, timedelta
from sparse_event_tensor import Tokenizer, SparseTensor

tok = Tokenizer()
tok.register_many(["motion", "person", "car", "sound",
                    "front_door", "garage", "backyard",
                    "high", "medium", "low"])

rime = SparseTensor(
    tokenizer=tok,
    cat_channels=["type", "source", "level"],
    num_channels=["score", "duration"],
    shard_width=86400,
    origin=datetime(2026, 1, 1),
    wal_path="events.wal",
)

rime.insert_at(
    datetime(2026, 1, 1, 8, 30),
    cat={"type": "motion", "source": "front_door", "level": "high"},
    num={"score": 0.94, "duration": 12.0},
)

# Sparse — not all fields required
rime.insert_at(datetime(2026, 1, 1, 14, 0), num={"score": 0.5})
rime.insert_at(datetime(2026, 1, 2, 10, 0), cat={"type": "person", "source": "garage"})

rime.compile()

events = rime.query_range(datetime(2026, 1, 1), datetime(2026, 1, 2, 23, 59, 59))
```

## Query API

### Decoded dicts

```python
# Range query — O(1) locate via indptr + O(k) read
rime.query(start_slot, end_slot)
rime.query_range(start_dt, end_dt)

# Tag filter — bloom check then inverted index intersection
rime.query_range(start_dt, end_dt, where={"type": "motion"})
rime.query_range(start_dt, end_dt, where={"type": "person", "source": "front_door"})

# Returns:
# [{"slot": 30600, "type": "motion", "_tok_type": 1, "score": 0.94, ...}, ...]

# Raw token IDs (skip decode)
rime.query(30600, 30650, decode=False)
```

### Raw numpy arrays

```python
# 6 arrays: cat_slots, cat_chs, cat_vals, num_slots, num_chs, num_vals
cs, cc, cv, ns, nc, nv = rime.query_tensors(30600, 30650)

# Single slot
cat_chs, cat_vals, num_chs, num_vals = rime.query_slot_raw(30600)
```

### Aggregation

```python
rime.count_in_range(0, 86399)        # vectorized via indptr
rime.density_in_range(0, 86399)      # fraction of occupied slots
30600 in rime                         # O(1) membership
len(rime)                             # total events across shards
```

## Shard lifecycle

### Sharding

Shards are created on first insert into their time range. `shard_width=86400` with 1-second resolution gives one shard per day.

```python
rime.insert(0, ...)       # → shard 0
rime.insert(86400, ...)   # → shard 1
rime.insert(172800, ...)  # → shard 2
```

### Retention

```python
rime.drop_before(datetime(2026, 1, 5))        # drop everything before a date
rime.retention(max_age=timedelta(days=7))      # keep last 7 days
rime.drop_shard(0)                             # drop specific shard
```

### Rollup (downsampling)

```python
rolled = rime.rollup(shard_id=0, factor=3600)  # 1-hour buckets
# Categoricals: mode per window
# Numerics: mean per window
# rolled.width == 24
rime._shards[0] = rolled                       # replace in-place
```

### Compaction

```python
rime.compact([0, 1, 2])
# Merges into one shard covering 3 days, single CSR + tag index + bloom
```

## Persistence

### Save / Load

```python
rime.save("rime_db/")                        # .npz per shard + meta.json
rime.save("rime_db/", compress=True)          # + RLE/delta on top

loaded = SparseTensor.load("rime_db/")
loaded.insert_at(datetime(2026, 1, 3, 8, 0), cat={"type": "motion"})  # works after load
```

File layout:

```
rime_db/
├── meta.json
├── shard_0.npz
├── shard_1.npz
└── shard_2.npz
events.wal                # truncated on compile
```

Save always uses `np.savez_compressed` (zlib), so shard files get baseline compression even without the RLE flag. The `compress=True` flag adds RLE on categorical values and delta encoding on `indptr` on top of that.

### WAL recovery

```python
rime = SparseTensor(..., wal_path="events.wal")
rime.recover()  # replays WAL without double-writing, then compiles
```

### JSON export

```python
payload = rime.export_json("events.json")
# {"meta": {...}, "vocab": {...}, "events": [{slot, ts, type, score, ...}, ...]}
```

## Column compression

When `compress=True`:

| Data | Encoding | Rationale |
|------|----------|-----------|
| `indptr` | Delta | Monotonically increasing → small deltas |
| `cat_chans` | RLE | Long runs of the same channel index |
| `cat_vals` | RLE | Repeated token IDs (same camera across 1000 events → 2 values) |
| `num_chans` | RLE | Same pattern as cat_chans |
| `num_vals` | Raw float64 | Continuous values don't compress well with RLE |

```python
from sparse_event_tensor import rle_encode, rle_decode, delta_encode, delta_decode
import numpy as np

vals, counts = rle_encode(np.array([1, 1, 1, 2, 2, 3]))
# vals=[1,2,3], counts=[3,2,1]
original = rle_decode(vals, counts)

deltas = delta_encode(np.array([100, 105, 110, 200]))
# [100, 5, 5, 90]
original = delta_decode(deltas)
```

## How CSR range queries work

The `indptr` array is the core structure. For a shard with `width=86400`:

```
indptr: [0, 0, 0, ..., 3, ..., 6, ...]
         ^slot 0        ^slot 30600  ^slot 30601

# Single slot lookup:
i0, i1 = indptr[30600], indptr[30601]   # O(1)
entries = chans[i0:i1], vals[i0:i1]     # O(k)

# Range [30600, 30650]:
i0, i1 = indptr[30600], indptr[30651]   # still O(1)
entries = chans[i0:i1], vals[i0:i1]     # O(k)
```

Slot reconstruction within a range uses `np.repeat` on the active counts from `indptr` — fully vectorized, no Python loop.

## Performance

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| `insert()` | O(1) | Append to COO list |
| `compile()` | O(n log n) | Sort + indptr build + tag index + bloom |
| `query(a, b)` | O(1) + O(k) | indptr lookup + read k entries |
| `query(..., where=)` | O(1) bloom + O(m) intersect | m = matching slots from tag index |
| `count_in_range(a, b)` | O(b−a) vectorized | indptr slice, no Python loop |
| `drop_shard()` | O(1) | Dict pop |
| `compact([...])` | O(n) | Merge + recompile |

## Running tests

```bash
python test_sparse_tensor.py -v
```

## Dependencies

- **NumPy**
- **Python 3.10+**

## License
