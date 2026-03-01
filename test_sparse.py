import unittest
import numpy as np
import os
import json
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from sparse_event_tensor import (
    Tokenizer, SparseTensor, BloomFilter,
    rle_encode, rle_decode, delta_encode, delta_decode,
)


#  Helpers
def make_tok():
    return Tokenizer({
        "motion": 1, "person": 2, "car": 3, "sound": 4, "tamper": 5,
        "package": 6, "drone": 7, "animal": 8,
        "front_door": 10, "garage": 11, "backyard": 12, "driveway": 13,
        "high": 20, "medium": 21, "low": 22, "critical": 25,
        "cam_01": 40, "cam_02": 41,
    })


def make_db(tok=None, **kw):
    tok = tok or make_tok()
    defaults = dict(
        tokenizer=tok,
        cat_channels=["type", "source", "level", "camera"],
        num_channels=["score", "duration"],
        shard_width=86400,
        origin=datetime(2026, 1, 1),
    )
    defaults.update(kw)
    return SparseTensor(**defaults)


def make_populated_db():
    db = make_db()
    db.insert_at(datetime(2026, 1, 1, 8, 30),
        cat={"type": "motion", "source": "front_door", "level": "high", "camera": "cam_01"},
        num={"score": 0.94, "duration": 12.0})
    db.insert_at(datetime(2026, 1, 1, 8, 30, 45),
        cat={"type": "person", "source": "front_door", "level": "high", "camera": "cam_01"},
        num={"score": 0.97})
    db.insert_at(datetime(2026, 1, 1, 14, 0),
        cat={"type": "car", "source": "driveway", "level": "medium", "camera": "cam_02"},
        num={"score": 0.85, "duration": 20.0})
    db.insert_at(datetime(2026, 1, 1, 22, 0),
        cat={"type": "sound", "source": "backyard", "level": "low"},
        num={"score": 0.55})
    # Day 2
    db.insert_at(datetime(2026, 1, 2, 7, 15),
        cat={"type": "motion", "source": "garage", "level": "medium", "camera": "cam_02"},
        num={"score": 0.78})
    db.insert_at(datetime(2026, 1, 2, 10, 0),
        cat={"type": "person", "source": "front_door", "level": "high", "camera": "cam_01"},
        num={"score": 0.92, "duration": 5.0})
    db.insert_at(datetime(2026, 1, 2, 18, 30),
        cat={"type": "tamper", "source": "garage", "level": "critical", "camera": "cam_02"},
        num={"score": 0.99})
    # Day 3
    db.insert_at(datetime(2026, 1, 3, 12, 0),
        cat={"type": "animal", "source": "backyard", "level": "low"},
        num={"score": 0.41})
    db.compile()
    return db


#  Tokenizer
class TestTokenizer(unittest.TestCase):

    def test_encode_decode_roundtrip(self):
        t = make_tok()
        self.assertEqual(t.encode_one("motion"), 1)
        self.assertEqual(t.decode_one(1), "motion")

    def test_register_auto_id(self):
        t = make_tok()
        tid = t.register("smoke")
        self.assertEqual(t.encode_one("smoke"), tid)
        self.assertEqual(t.decode_one(tid), "smoke")

    def test_register_explicit_id(self):
        t = make_tok()
        t.register("fire", 100)
        self.assertEqual(t.encode_one("fire"), 100)

    def test_register_duplicate_idempotent(self):
        t = make_tok()
        self.assertEqual(t.register("motion"), 1)

    def test_register_id_conflict(self):
        t = make_tok()
        with self.assertRaises(ValueError):
            t.register("conflict", 1)

    def test_encode_unknown(self):
        t = make_tok()
        with self.assertRaises(KeyError):
            t.encode_one("unknown")

    def test_decode_unknown(self):
        t = make_tok()
        with self.assertRaises(KeyError):
            t.decode_one(9999)

    def test_register_many(self):
        t = make_tok()
        r = t.register_many(["flood", "earthquake"], start_id=200)
        self.assertEqual(r, {"flood": 200, "earthquake": 201})

    def test_pattern_invalidated(self):
        t = make_tok()
        t.encode("motion")
        self.assertIsNotNone(t._pattern)
        t.register("new_tok")
        self.assertIsNone(t._pattern)

    def test_longest_match_first(self):
        t = Tokenizer({"sensor": 1, "sensor_a": 2})
        self.assertEqual(t.encode("sensor_a"), [2])


#  Core insert / compile / query
class TestCoreInsertQuery(unittest.TestCase):

    def test_insert_and_query_single(self):
        db = make_db()
        db.insert(100, cat={"type": "motion", "source": "front_door"}, num={"score": 0.9})
        db.compile()
        r = db.query(100, 100)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["type"], "motion")
        self.assertEqual(r[0]["source"], "front_door")
        self.assertAlmostEqual(r[0]["score"], 0.9, places=4)

    def test_insert_cat_only(self):
        db = make_db()
        db.insert(200, cat={"type": "sound"})
        db.compile()
        r = db.query(200, 200)
        self.assertEqual(len(r), 1)
        self.assertIn("type", r[0])
        self.assertNotIn("score", r[0])

    def test_insert_num_only(self):
        db = make_db()
        db.insert(300, num={"score": 0.5, "duration": 3.0})
        db.compile()
        r = db.query(300, 300)
        self.assertEqual(len(r), 1)
        self.assertNotIn("type", r[0])
        self.assertAlmostEqual(r[0]["score"], 0.5, places=4)

    def test_insert_partial_channels(self):
        db = make_db()
        db.insert(400, cat={"type": "motion"})
        db.compile()
        r = db.query(400, 400)
        self.assertEqual(r[0]["type"], "motion")
        self.assertNotIn("source", r[0])

    def test_query_empty_range(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        self.assertEqual(db.query(200, 300), [])

    def test_query_range_day1(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 1, 23, 59, 59))
        self.assertEqual(len(r), 4)

    def test_query_cross_shard(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 3, 23, 59, 59))
        self.assertEqual(len(r), 8)

    def test_query_decode_false(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        r = db.query(100, 100, decode=False)
        self.assertEqual(r[0]["type"], 1)  # raw token ID

    def test_query_includes_token_ids(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        r = db.query(100, 100, decode=True)
        self.assertEqual(r[0]["_tok_type"], 1)

    def test_auto_compile_on_query(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        r = db.query(100, 100)
        self.assertEqual(len(r), 1)

    def test_insert_after_compile_marks_dirty(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        self.assertTrue(db._shards[0].compiled)
        db.insert(200, cat={"type": "person"})
        self.assertFalse(db._shards[0].compiled)
        r = db.query(100, 200)
        self.assertEqual(len(r), 2)

    def test_insert_negative_slot(self):
        db = make_db()
        with self.assertRaises(ValueError):
            db.insert(-1, cat={"type": "motion"})

    def test_insert_unknown_channel(self):
        db = make_db()
        with self.assertRaises(KeyError):
            db.insert(100, cat={"nonexistent": "motion"})

    def test_insert_unknown_token(self):
        db = make_db()
        with self.assertRaises(KeyError):
            db.insert(100, cat={"type": "nonexistent_type"})

    def test_query_slot_raw(self):
        db = make_db()
        db.insert(100, cat={"type": "motion", "source": "front_door"}, num={"score": 0.9})
        db.compile()
        cc, cv, nc, nv = db.query_slot_raw(100)
        self.assertIn(0, cc.tolist())  # channel 0 = type
        self.assertIn(1, cv.tolist())  # token 1 = motion

    def test_query_tensors(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"}, num={"score": 0.9})
        db.insert(200, cat={"type": "person"}, num={"score": 0.8})
        db.compile()
        cs, cc, cv, ns, nc, nv = db.query_tensors(100, 200)
        self.assertEqual(len(cs), 2)
        self.assertEqual(len(ns), 2)

    def test_query_tensors_cross_shard(self):
        db = make_populated_db()
        cs, cc, cv, ns, nc, nv = db.query_tensors(0, 86400 * 3 - 1)
        self.assertGreater(len(cs), 0)
        self.assertGreater(len(ns), 0)

    def test_events_sorted_by_slot(self):
        db = make_db()
        db.insert(300, cat={"type": "car"})
        db.insert(100, cat={"type": "motion"})
        db.insert(200, cat={"type": "person"})
        db.compile()
        r = db.query(0, 86399)
        slots = [e["slot"] for e in r]
        self.assertEqual(slots, sorted(slots))


#  Sharding
class TestSharding(unittest.TestCase):

    def test_auto_shard_creation(self):
        db = make_db()
        db.insert(0, cat={"type": "motion"})
        db.insert(86400, cat={"type": "person"})
        db.insert(86400 * 2, cat={"type": "car"})
        self.assertEqual(len(db._shards), 3)

    def test_shard_routing(self):
        db = make_db()
        sid, local = db._route(86400 + 100)
        self.assertEqual(sid, 1)
        self.assertEqual(local, 100)

    def test_shard_isolation(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.insert(86400 + 100, cat={"type": "person"})
        db.compile()
        r0 = db.query(0, 86399)
        r1 = db.query(86400, 86400 * 2 - 1)
        self.assertEqual(len(r0), 1)
        self.assertEqual(r0[0]["type"], "motion")
        self.assertEqual(len(r1), 1)
        self.assertEqual(r1[0]["type"], "person")


#  Aggregation
class TestAggregation(unittest.TestCase):

    def test_count_in_range(self):
        db = make_populated_db()
        self.assertEqual(db.count_in_range(0, 86399), 4)

    def test_count_cross_shard(self):
        db = make_populated_db()
        self.assertEqual(db.count_in_range(0, 86400 * 3 - 1), 8)

    def test_density(self):
        db = make_populated_db()
        d = db.density_in_range(0, 86399)
        self.assertAlmostEqual(d, 4 / 86400, places=8)

    def test_contains(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        self.assertIn(100, db)
        self.assertNotIn(200, db)

    def test_len(self):
        db = make_populated_db()
        self.assertEqual(len(db), 8)


#  Tag-filtered queries (inverted index)
class TestTagIndex(unittest.TestCase):

    def test_where_single_tag(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 3, 23, 59, 59),
                           where={"type": "motion"})
        self.assertEqual(len(r), 2)
        self.assertTrue(all(e["type"] == "motion" for e in r))

    def test_where_multi_tag(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 3, 23, 59, 59),
                           where={"type": "person", "source": "front_door"})
        self.assertEqual(len(r), 2)
        self.assertTrue(all(e["type"] == "person" and e["source"] == "front_door" for e in r))

    def test_where_no_match(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 3, 23, 59, 59),
                           where={"type": "drone"})
        self.assertEqual(r, [])

    def test_where_narrows_to_range(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 2), datetime(2026, 1, 2, 23, 59, 59),
                           where={"type": "motion"})
        self.assertEqual(len(r), 1)


#  Retention
class TestRetention(unittest.TestCase):

    def test_drop_shard(self):
        db = make_populated_db()
        db.drop_shard(0)
        self.assertNotIn(0, db._shards)
        self.assertEqual(db.num_shards, 2)

    def test_drop_before(self):
        db = make_populated_db()
        db.drop_before(datetime(2026, 1, 2))
        self.assertNotIn(0, db._shards)
        self.assertIn(1, db._shards)

    def test_retention_by_age(self):
        db = make_populated_db()
        db.retention(max_age=timedelta(days=1))
        self.assertNotIn(0, db._shards)
        self.assertNotIn(1, db._shards)
        self.assertIn(2, db._shards)

    def test_retention_no_shards(self):
        db = make_db()
        db.retention(max_age=timedelta(days=1))  # no crash


#  Rollup
class TestRollup(unittest.TestCase):

    def test_rollup_reduces_slots(self):
        db = make_populated_db()
        rolled = db.rollup(0, factor=3600)
        self.assertIsNotNone(rolled)
        self.assertEqual(rolled.width, 24)
        self.assertGreater(rolled.num_events, 0)
        self.assertLessEqual(rolled.num_events, 4)

    def test_rollup_numeric_mean(self):
        db = make_db()
        db.insert(100, num={"score": 0.8})
        db.insert(200, num={"score": 0.4})
        db.compile()
        rolled = db.rollup(0, factor=3600)
        ch, val = rolled.num_csr.query_slot(0)
        if len(ch) > 0:
            score_mask = ch == 0
            if score_mask.any():
                self.assertAlmostEqual(val[score_mask][0], 0.6, places=4)

    def test_rollup_categorical_mode(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.insert(200, cat={"type": "motion"})
        db.insert(300, cat={"type": "motion"})
        db.insert(400, cat={"type": "person"})
        db.compile()
        rolled = db.rollup(0, factor=3600)
        ch, val = rolled.cat_csr.query_slot(0)
        type_mask = ch == 0
        self.assertEqual(val[type_mask][0], 1)  # motion=1

    def test_rollup_missing_shard(self):
        db = make_db()
        self.assertIsNone(db.rollup(99))


#  WAL
class TestWAL(unittest.TestCase):

    def test_wal_writes_and_replays(self):
        d = tempfile.mkdtemp()
        try:
            wal_path = os.path.join(d, "test.wal")
            db = make_db(wal_path=wal_path)
            db.insert(100, cat={"type": "motion"}, num={"score": 0.9})
            db.insert(200, cat={"type": "person"}, num={"score": 0.8})
            db.wal.close()
            entries = list(db.wal.replay())
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0][0], 100)
        finally:
            shutil.rmtree(d)

    def test_wal_truncated_on_compile(self):
        d = tempfile.mkdtemp()
        try:
            wal_path = os.path.join(d, "test.wal")
            db = make_db(wal_path=wal_path)
            db.insert(100, cat={"type": "motion"})
            db.compile()
            self.assertEqual(list(db.wal.replay()), [])
            db.wal.close()
        finally:
            shutil.rmtree(d)

    def test_recovery(self):
        d = tempfile.mkdtemp()
        try:
            wal_path = os.path.join(d, "test.wal")
            db1 = make_db(wal_path=wal_path)
            db1.insert(100, cat={"type": "motion"}, num={"score": 0.9})
            db1.wal.close()

            db2 = make_db(wal_path=wal_path)
            db2.recover()
            r = db2.query(100, 100)
            self.assertEqual(len(r), 1)
            self.assertEqual(r[0]["type"], "motion")
            db2.wal.close()
        finally:
            shutil.rmtree(d)


#  Save / Load
class TestSaveLoad(unittest.TestCase):

    def test_roundtrip(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            db.save(d)
            loaded = SparseTensor.load(d)
            self.assertEqual(loaded.num_shards, db.num_shards)
            self.assertEqual(loaded.num_events, db.num_events)
            orig = db.query(0, 86400 * 3 - 1)
            loaded_r = loaded.query(0, 86400 * 3 - 1)
            self.assertEqual(len(orig), len(loaded_r))
            for o, l in zip(orig, loaded_r):
                self.assertEqual(o["slot"], l["slot"])
                if "type" in o:
                    self.assertEqual(o["type"], l["type"])
        finally:
            shutil.rmtree(d)

    def test_insert_after_load(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            db.save(d)
            loaded = SparseTensor.load(d)
            loaded.insert(500, cat={"type": "drone", "source": "backyard"})
            loaded.compile()
            r = loaded.query(500, 500)
            self.assertEqual(r[0]["type"], "drone")
        finally:
            shutil.rmtree(d)

    def test_creates_directory(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        nested = os.path.join(d, "a", "b", "c")
        try:
            db.save(nested)
            self.assertTrue(os.path.exists(nested))
            self.assertTrue(os.path.exists(os.path.join(nested, "meta.json")))
        finally:
            shutil.rmtree(d)

    def test_meta_json(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            db.save(d)
            meta = json.loads(Path(os.path.join(d, "meta.json")).read_text())
            self.assertEqual(meta["shard_width"], 86400)
            self.assertEqual(meta["cat_channels"], ["type", "source", "level", "camera"])
            self.assertIn("vocab", meta)
        finally:
            shutil.rmtree(d)


#  Export JSON
class TestExportJSON(unittest.TestCase):

    def test_all_events(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "events.json")
            payload = db.export_json(path)
            self.assertEqual(len(payload["events"]), 8)
        finally:
            shutil.rmtree(d)

    def test_meta_fields(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            payload = db.export_json(os.path.join(d, "events.json"))
            m = payload["meta"]
            for key in ["channels_cat", "channels_num", "nnz_cat", "nnz_num",
                        "num_events", "density", "num_shards"]:
                self.assertIn(key, m)
        finally:
            shutil.rmtree(d)

    def test_timestamps(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            payload = db.export_json(os.path.join(d, "events.json"))
            for e in payload["events"]:
                self.assertIn("ts", e)
                self.assertIn("slot", e)
        finally:
            shutil.rmtree(d)


#  Bloom Filter
class TestBloomFilter(unittest.TestCase):

    def test_built_on_compile(self):
        db = make_db()
        db.insert(100, cat={"type": "motion", "source": "front_door"})
        db.compile()
        self.assertIsNotNone(db._shards[0].bloom)

    def test_positive(self):
        db = make_db()
        db.insert(100, cat={"type": "motion", "source": "front_door"})
        db.compile()
        bloom = db._shards[0].bloom
        self.assertTrue(bloom.might_contain(0, 1))   # type=motion
        self.assertTrue(bloom.might_contain(1, 10))  # source=front_door

    def test_negative(self):
        db = make_db()
        db.insert(100, cat={"type": "motion"})
        db.compile()
        bloom = db._shards[0].bloom
        self.assertFalse(bloom.might_contain(0, 7))   # drone never inserted
        self.assertFalse(bloom.might_contain(0, 99))

    def test_skips_shards_in_where(self):
        db = make_populated_db()
        r = db.query_range(datetime(2026, 1, 1), datetime(2026, 1, 3, 23, 59, 59),
                           where={"type": "animal"})
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["type"], "animal")

    def test_standalone(self):
        bf = BloomFilter(size=1024, num_hashes=4)
        bf.add(0, 1)
        bf.add(1, 10)
        self.assertTrue(bf.might_contain(0, 1))
        self.assertTrue(bf.might_contain(1, 10))
        self.assertFalse(bf.might_contain(0, 999))

    def test_no_false_negatives(self):
        bf = BloomFilter(size=4096, num_hashes=5)
        pairs = [(ch, val) for ch in range(10) for val in range(100)]
        for ch, val in pairs:
            bf.add(ch, val)
        for ch, val in pairs:
            self.assertTrue(bf.might_contain(ch, val), f"False neg: ({ch},{val})")

    def test_serialization(self):
        bf = BloomFilter(size=1024, num_hashes=4)
        bf.add(0, 1)
        bf.add(1, 10)
        data = bf.to_bytes()
        bf2 = BloomFilter.from_bytes(data)
        self.assertTrue(bf2.might_contain(0, 1))
        self.assertTrue(bf2.might_contain(1, 10))
        self.assertFalse(bf2.might_contain(0, 999))

    def test_saved_with_shard(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            db.save(d)
            loaded = SparseTensor.load(d)
            for shard in loaded._shards.values():
                self.assertIsNotNone(shard.bloom)
        finally:
            shutil.rmtree(d)


#  Column Compression
class TestColumnCompression(unittest.TestCase):

    def test_rle_roundtrip(self):
        orig = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 1], dtype=np.int64)
        vals, counts = rle_encode(orig)
        restored = rle_decode(vals, counts)
        np.testing.assert_array_equal(orig, restored)

    def test_rle_single(self):
        orig = np.array([42], dtype=np.int64)
        vals, counts = rle_encode(orig)
        np.testing.assert_array_equal(rle_decode(vals, counts), orig)

    def test_rle_empty(self):
        orig = np.array([], dtype=np.int64)
        vals, counts = rle_encode(orig)
        self.assertEqual(len(rle_decode(vals, counts)), 0)

    def test_rle_compression_ratio(self):
        data = np.array([40] * 500 + [41] * 500, dtype=np.int64)
        vals, counts = rle_encode(data)
        self.assertEqual(len(vals), 2)

    def test_delta_roundtrip(self):
        orig = np.array([100, 105, 110, 200, 300], dtype=np.int64)
        restored = delta_decode(delta_encode(orig))
        np.testing.assert_array_equal(orig, restored)

    def test_delta_empty(self):
        orig = np.array([], dtype=np.int64)
        self.assertEqual(len(delta_decode(delta_encode(orig))), 0)

    def test_delta_single(self):
        orig = np.array([42], dtype=np.int64)
        np.testing.assert_array_equal(delta_decode(delta_encode(orig)), orig)

    def test_compressed_save_load(self):
        db = make_populated_db()
        d = tempfile.mkdtemp()
        try:
            db.save(d, compress=True)
            loaded = SparseTensor.load(d)
            orig = db.query(0, 86400 * 3 - 1)
            loaded_r = loaded.query(0, 86400 * 3 - 1)
            self.assertEqual(len(orig), len(loaded_r))
            for o, l in zip(orig, loaded_r):
                self.assertEqual(o["slot"], l["slot"])
        finally:
            shutil.rmtree(d)

    def test_compressed_smaller(self):
        db = make_db()
        for i in range(1000):
            db.insert(i, cat={"type": "motion", "source": "front_door",
                              "level": "high", "camera": "cam_01"},
                         num={"score": 0.9})
        db.compile()
        d = tempfile.mkdtemp()
        try:
            raw_dir = os.path.join(d, "raw")
            comp_dir = os.path.join(d, "comp")
            db.save(raw_dir, compress=False)
            db.save(comp_dir, compress=True)
            raw_size = os.path.getsize(os.path.join(raw_dir, "shard_0.npz"))
            comp_size = os.path.getsize(os.path.join(comp_dir, "shard_0.npz"))
            self.assertLess(comp_size, raw_size)
        finally:
            shutil.rmtree(d)


#  Compaction
class TestCompaction(unittest.TestCase):

    def test_merges_shards(self):
        db = make_populated_db()
        orig_events = len(db.query(0, 86400 * 2 - 1))
        db.compact([0, 1])
        self.assertEqual(db.num_shards, 2)
        merged = db.query(0, 86400 * 2 - 1)
        self.assertEqual(len(merged), orig_events)

    def test_preserves_data(self):
        db = make_populated_db()
        before = db.query(0, 86400 * 3 - 1)
        db.compact([0, 1, 2])
        after = db.query(0, 86400 * 3 - 1)
        self.assertEqual(len(before), len(after))
        for b, a in zip(before, after):
            self.assertEqual(b["slot"], a["slot"])
            if "type" in b:
                self.assertEqual(b["type"], a["type"])

    def test_single_shard_noop(self):
        db = make_populated_db()
        n = db.num_events
        db.compact([0])
        self.assertEqual(db.num_events, n)

    def test_updates_tag_index(self):
        db = make_populated_db()
        db.compact([0, 1])
        r = db.query(0, 86400 * 2 - 1, where={"type": "motion"})
        self.assertEqual(len(r), 2)

    def test_updates_bloom(self):
        db = make_populated_db()
        db.compact([0, 1])
        merged_sid = min(db._shards.keys())
        bloom = db._shards[merged_sid].bloom
        self.assertTrue(bloom.might_contain(0, 1))   # motion
        self.assertTrue(bloom.might_contain(0, 5))   # tamper

    def test_empty_list(self):
        db = make_populated_db()
        n = db.num_shards
        db.compact([])
        self.assertEqual(db.num_shards, n)

    def test_nonexistent_shard(self):
        db = make_populated_db()
        n = db.num_events
        db.compact([0, 99])
        self.assertEqual(db.num_events, n)

#  Edge cases
class TestEdgeCases(unittest.TestCase):

    def test_empty_tensor(self):
        db = make_db()
        db.compile()
        self.assertEqual(len(db), 0)
        self.assertEqual(db.query(0, 86399), [])

    def test_shard_boundary(self):
        db = make_db()
        db.insert(86399, cat={"type": "motion"})
        db.insert(86400, cat={"type": "person"})
        db.compile()
        self.assertEqual(db.num_shards, 2)
        r = db.query(86399, 86400)
        self.assertEqual(len(r), 2)

    def test_many_channels_same_slot(self):
        db = make_db()
        db.insert(100, cat={"type": "motion", "source": "front_door",
                            "level": "high", "camera": "cam_01"},
                       num={"score": 0.9, "duration": 5.0})
        db.compile()
        r = db.query(100, 100)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["type"], "motion")
        self.assertEqual(r[0]["source"], "front_door")
        self.assertAlmostEqual(r[0]["score"], 0.9, places=4)
        self.assertAlmostEqual(r[0]["duration"], 5.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
