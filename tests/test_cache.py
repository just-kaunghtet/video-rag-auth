from vidauth.cache import Cache, params_hash
from vidauth.schemas import Shot, ShotResult


def test_put_get_and_hash_invalidation(tmp_path):
    c = Cache(tmp_path)
    res = ShotResult(video_id="v1", detector="content", shots=[Shot(idx=0, start=0, end=3)])
    h1 = params_hash({"threshold": 27})
    c.put("v1", "shots", res, h1)
    assert c.has("v1", "shots", h1)
    assert not c.has("v1", "shots", params_hash({"threshold": 20}))  # changed params -> stale
    assert c.get("v1", "shots", ShotResult).shots[0].end == 3
    assert c.get("v1", "asr", ShotResult) is None


def test_corrupt_record_is_treated_as_missing(tmp_path):
    c = Cache(tmp_path)
    (c.video_dir("v1") / "shots.json").write_text("{not json", encoding="utf-8")
    assert not c.has("v1", "shots")
