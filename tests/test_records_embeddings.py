import numpy as np

from vidauth.config import Config
from vidauth.embeddings.embed import embed_video, load_embeddings
from vidauth.records.assemble import assemble_video_record, build_retrieval_text
from vidauth.schemas import (AsrFlags, AsrResult, AsrSegment, CaptionItem, CaptionResult, FrameCaption, Keyframe,
                             KeyframeResult, OcrResult, OcrTrack, Segment, SegmentResult, VideoMeta, Word)


def _fixture():
    meta = VideoMeta(video_id="v", path="v.mp4", sha256="x", size_bytes=1, duration_s=10.0, fps=25, width=640,
                     height=360, has_audio=True)
    segs = SegmentResult(video_id="v", segments=[
        Segment(idx=0, segment_id="v_s000", start=0, end=5, boundary_start="start", boundary_end="cut"),
        Segment(idx=1, segment_id="v_s001", start=5, end=10, boundary_start="cut", boundary_end="end")])
    words = [Word(w=" hello", t0=0.5, t1=1.0, p=0.9), Word(w=" world", t0=1.2, t1=1.8, p=0.8)]
    asr = AsrResult(video_id="v", model="m", language="en", flags=AsrFlags(),
                    segments=[AsrSegment(idx=0, start=0.5, end=1.8, text="hello world", words=words)])
    tr = lambda i, text, a, b, tag: OcrTrack(track_id=i, text=text, first_seen=a, last_seen=b, n_obs=2,
                                            mean_score=0.9, bbox=(0, 0.8, 1, 0.9), persistence=0.3, tag=tag)
    ocr = OcrResult(video_id="v", engine="e", sample_fps=1, frames_sampled=10, frames_with_text=4, tracks=[
        tr(0, "BREAKING NEWS", 1, 3, "subtitle"), tr(1, "@creator", 0, 10, "watermark_candidate")])
    kfs = KeyframeResult(video_id="v", keyframes=[Keyframe(segment_id="v_s000", k=0, t=1.0, path="/tmp/a.jpg"),
                                                  Keyframe(segment_id="v_s001", k=0, t=6.0, path="/tmp/b.jpg")])
    caps = CaptionResult(video_id="v", model="m", prompt_version="v1", items=[
        CaptionItem(segment_id="v_s000", t=1.0, path="/tmp/a.jpg",
                    caption=FrameCaption(description="A man at a desk.", visible_text=["BREAKING NEWS", "LIVE"])),
        CaptionItem(segment_id="v_s001", t=6.0, path="/tmp/b.jpg", error="timeout")])
    return meta, segs, asr, ocr, kfs, caps


def test_assemble_records_flags_and_text():
    rec = assemble_video_record(*_fixture(), Config())
    s0, s1 = rec.segments
    assert s0.asr_text == "hello world" and round(s0.asr_conf, 2) == 0.85
    assert [o.text for o in s0.ocr] == ["BREAKING NEWS"] and [w.text for w in s0.watermarks] == ["@creator"]
    assert not s0.flags.no_speech and not s0.flags.no_ocr and not s0.flags.no_captions
    # second segment: no speech, only a watermark, caption failed
    assert s1.flags.no_speech and s1.flags.no_ocr and s1.flags.no_captions and s1.asr_conf is None
    assert s1.text_for_retrieval == ""
    # screen text deduplicated across OCR and caption, watermarks excluded
    assert s0.text_for_retrieval == ("Speech: hello world\nOn-screen text: BREAKING NEWS | LIVE\n"
                                     "Visual: A man at a desk.")
    assert rec.provenance["captions_model"] == "m" and rec.language == "en"


def test_build_retrieval_text_empty():
    assert build_retrieval_text("", [], []) == ""


class FakeText:
    def encode(self, texts):
        out = np.zeros((len(texts), 4), np.float32)
        for i, t in enumerate(texts):
            out[i, len(t) % 4] = 1.0
        return out

    def close(self):
        pass


class FakeImage:
    def encode(self, paths):
        return np.ones((len(paths), 3), np.float32)

    def close(self):
        pass


def test_embed_video_roundtrip(tmp_path):
    rec = assemble_video_record(*_fixture(), Config())
    out = tmp_path / "e.npz"
    res = embed_video(rec, FakeText(), FakeImage(), out, "t-model", "i-model")
    assert (res.n_segments, res.n_keyframes, res.text_dim, res.image_dim) == (2, 2, 4, 3)
    z = load_embeddings(out)
    assert z["text"].dtype == np.float16 and z["text"].shape == (2, 4)
    assert z["text_valid"].tolist() == [True, False]          # empty segment text is masked
    assert z["image_segment_idx"].tolist() == [0, 1] and z["image"].shape == (2, 3)