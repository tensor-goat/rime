# Rime

Sparse time-indexed event storage.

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

## Running example

```bash
python sparse_event_tensor.py 

Ingesting 3 days of synthetic telemetry...
Compiling shards...
SparseTensor
  shard_width:  86400
  shards:       3 ([0, 1, 2])
  cat_channels: ['status', 'sensor']
  num_channels: ['temperature', 'pressure']
  total events: 51840
  vocab:        6 tokens
  shard 0: 17280 events, nnz_cat=34560, nnz_num=34560
  shard 1: 17280 events, nnz_cat=34560, nnz_num=34560
  shard 2: 17280 events, nnz_cat=34560, nnz_num=34560

Query: All FAIL events from sensorA across 3 days
Returned 0 events

Extracting raw tensors for entire range...
Tensor shapes:
  cat_slots: (103680,)
  cat_vals : (103680,)
  num_vals : (103680,)

Rolling up shard 0 to hourly buckets...
After rollup:
SparseTensor
  shard_width:  86400
  shards:       3 ([0, 1, 2])
  cat_channels: ['status', 'sensor']
  num_channels: ['temperature', 'pressure']
  total events: 34584
  vocab:        6 tokens
  shard 0: 24 events, nnz_cat=48, nnz_num=48
  shard 1: 17280 events, nnz_cat=34560, nnz_num=34560
  shard 2: 17280 events, nnz_cat=34560, nnz_num=34560

Saving compressed snapshot...
Loading snapshot...
Loaded:
SparseTensor
  shard_width:  86400
  shards:       3 ([0, 1, 2])
  cat_channels: ['status', 'sensor']
  num_channels: ['temperature', 'pressure']
  total events: 34584
  vocab:        6 tokens
  shard 0: 24 events, nnz_cat=48, nnz_num=48
  shard 1: 17280 events, nnz_cat=34560, nnz_num=34560
  shard 2: 17280 events, nnz_cat=34560, nnz_num=34560

Compacting shards 1 and 2...
After compaction:
SparseTensor
  shard_width:  86400
  shards:       2 ([0, 1])
  cat_channels: ['status', 'sensor']
  num_channels: ['temperature', 'pressure']
  total events: 34584
  vocab:        6 tokens
  shard 0: 24 events, nnz_cat=48, nnz_num=48
  shard 1: 34560 events, nnz_cat=69120, nnz_num=69120

Applying retention: keep last 1 day only...
After retention:
SparseTensor
  shard_width:  86400
  shards:       1 ([1])
  cat_channels: ['status', 'sensor']
  num_channels: ['temperature', 'pressure']
  total events: 34560
  vocab:        6 tokens
  shard 1: 34560 events, nnz_cat=69120, nnz_num=69120

Exporting JSON snapshot...
Exported:
  events: 34560
  density: 0.2
=== Demo Complete ===
```

## Running tests

```bash
test_sparse.py 
test_contains (__main__.TestAggregation.test_contains) ... ok
test_count_cross_shard (__main__.TestAggregation.test_count_cross_shard) ... ok
test_count_in_range (__main__.TestAggregation.test_count_in_range) ... ok
test_density (__main__.TestAggregation.test_density) ... ok
test_len (__main__.TestAggregation.test_len) ... ok
test_built_on_compile (__main__.TestBloomFilter.test_built_on_compile) ... ok
test_negative (__main__.TestBloomFilter.test_negative) ... ok
test_no_false_negatives (__main__.TestBloomFilter.test_no_false_negatives) ... ok
test_positive (__main__.TestBloomFilter.test_positive) ... ok
test_saved_with_shard (__main__.TestBloomFilter.test_saved_with_shard) ... ok
test_serialization (__main__.TestBloomFilter.test_serialization) ... ok
test_skips_shards_in_where (__main__.TestBloomFilter.test_skips_shards_in_where) ... ok
test_standalone (__main__.TestBloomFilter.test_standalone) ... ok
test_compressed_save_load (__main__.TestColumnCompression.test_compressed_save_load) ... ok
test_compressed_smaller (__main__.TestColumnCompression.test_compressed_smaller) ... ok
test_delta_empty (__main__.TestColumnCompression.test_delta_empty) ... ok
test_delta_roundtrip (__main__.TestColumnCompression.test_delta_roundtrip) ... ok
test_delta_single (__main__.TestColumnCompression.test_delta_single) ... ok
test_rle_compression_ratio (__main__.TestColumnCompression.test_rle_compression_ratio) ... ok
test_rle_empty (__main__.TestColumnCompression.test_rle_empty) ... ok
test_rle_roundtrip (__main__.TestColumnCompression.test_rle_roundtrip) ... ok
test_rle_single (__main__.TestColumnCompression.test_rle_single) ... ok
test_empty_list (__main__.TestCompaction.test_empty_list) ... ok
test_merges_shards (__main__.TestCompaction.test_merges_shards) ... ok
test_nonexistent_shard (__main__.TestCompaction.test_nonexistent_shard) ... ok
test_preserves_data (__main__.TestCompaction.test_preserves_data) ... ok
test_single_shard_noop (__main__.TestCompaction.test_single_shard_noop) ... ok
test_updates_bloom (__main__.TestCompaction.test_updates_bloom) ... ok
test_updates_tag_index (__main__.TestCompaction.test_updates_tag_index) ... ok
test_auto_compile_on_query (__main__.TestCoreInsertQuery.test_auto_compile_on_query) ... ok
test_events_sorted_by_slot (__main__.TestCoreInsertQuery.test_events_sorted_by_slot) ... ok
test_insert_after_compile_marks_dirty (__main__.TestCoreInsertQuery.test_insert_after_compile_marks_dirty) ... ok
test_insert_and_query_single (__main__.TestCoreInsertQuery.test_insert_and_query_single) ... ok
test_insert_cat_only (__main__.TestCoreInsertQuery.test_insert_cat_only) ... ok
test_insert_negative_slot (__main__.TestCoreInsertQuery.test_insert_negative_slot) ... ok
test_insert_num_only (__main__.TestCoreInsertQuery.test_insert_num_only) ... ok
test_insert_partial_channels (__main__.TestCoreInsertQuery.test_insert_partial_channels) ... ok
test_insert_unknown_channel (__main__.TestCoreInsertQuery.test_insert_unknown_channel) ... ok
test_insert_unknown_token (__main__.TestCoreInsertQuery.test_insert_unknown_token) ... ok
test_query_cross_shard (__main__.TestCoreInsertQuery.test_query_cross_shard) ... ok
test_query_decode_false (__main__.TestCoreInsertQuery.test_query_decode_false) ... ok
test_query_empty_range (__main__.TestCoreInsertQuery.test_query_empty_range) ... ok
test_query_includes_token_ids (__main__.TestCoreInsertQuery.test_query_includes_token_ids) ... ok
test_query_range_day1 (__main__.TestCoreInsertQuery.test_query_range_day1) ... ok
test_query_slot_raw (__main__.TestCoreInsertQuery.test_query_slot_raw) ... ok
test_query_tensors (__main__.TestCoreInsertQuery.test_query_tensors) ... ok
test_query_tensors_cross_shard (__main__.TestCoreInsertQuery.test_query_tensors_cross_shard) ... ok
test_empty_tensor (__main__.TestEdgeCases.test_empty_tensor) ... ok
test_many_channels_same_slot (__main__.TestEdgeCases.test_many_channels_same_slot) ... ok
test_shard_boundary (__main__.TestEdgeCases.test_shard_boundary) ... ok
test_all_events (__main__.TestExportJSON.test_all_events) ... ok
test_meta_fields (__main__.TestExportJSON.test_meta_fields) ... ok
test_timestamps (__main__.TestExportJSON.test_timestamps) ... ok
test_drop_before (__main__.TestRetention.test_drop_before) ... ok
test_drop_shard (__main__.TestRetention.test_drop_shard) ... ok
test_retention_by_age (__main__.TestRetention.test_retention_by_age) ... ok
test_retention_no_shards (__main__.TestRetention.test_retention_no_shards) ... ok
test_rollup_categorical_mode (__main__.TestRollup.test_rollup_categorical_mode) ... ok
test_rollup_missing_shard (__main__.TestRollup.test_rollup_missing_shard) ... ok
test_rollup_numeric_mean (__main__.TestRollup.test_rollup_numeric_mean) ... ok
test_rollup_reduces_slots (__main__.TestRollup.test_rollup_reduces_slots) ... ok
test_creates_directory (__main__.TestSaveLoad.test_creates_directory) ... ok
test_insert_after_load (__main__.TestSaveLoad.test_insert_after_load) ... ok
test_meta_json (__main__.TestSaveLoad.test_meta_json) ... ok
test_roundtrip (__main__.TestSaveLoad.test_roundtrip) ... ok
test_auto_shard_creation (__main__.TestSharding.test_auto_shard_creation) ... ok
test_shard_isolation (__main__.TestSharding.test_shard_isolation) ... ok
test_shard_routing (__main__.TestSharding.test_shard_routing) ... ok
test_where_multi_tag (__main__.TestTagIndex.test_where_multi_tag) ... ok
test_where_narrows_to_range (__main__.TestTagIndex.test_where_narrows_to_range) ... ok
test_where_no_match (__main__.TestTagIndex.test_where_no_match) ... ok
test_where_single_tag (__main__.TestTagIndex.test_where_single_tag) ... ok
test_decode_unknown (__main__.TestTokenizer.test_decode_unknown) ... ok
test_encode_decode_roundtrip (__main__.TestTokenizer.test_encode_decode_roundtrip) ... ok
test_encode_unknown (__main__.TestTokenizer.test_encode_unknown) ... ok
test_longest_match_first (__main__.TestTokenizer.test_longest_match_first) ... ok
test_pattern_invalidated (__main__.TestTokenizer.test_pattern_invalidated) ... ok
test_register_auto_id (__main__.TestTokenizer.test_register_auto_id) ... ok
test_register_duplicate_idempotent (__main__.TestTokenizer.test_register_duplicate_idempotent) ... ok
test_register_explicit_id (__main__.TestTokenizer.test_register_explicit_id) ... ok
test_register_id_conflict (__main__.TestTokenizer.test_register_id_conflict) ... ok
test_register_many (__main__.TestTokenizer.test_register_many) ... ok
test_recovery (__main__.TestWAL.test_recovery) ... ok
test_wal_truncated_on_compile (__main__.TestWAL.test_wal_truncated_on_compile) ... ok
test_wal_writes_and_replays (__main__.TestWAL.test_wal_writes_and_replays) ... ok

----------------------------------------------------------------------
Ran 85 tests in 0.549s

OK
```

## Dependencies

- **NumPy**
- **Python 3.10+**

## License
