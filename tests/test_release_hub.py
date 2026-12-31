"""The release package must resolve every published model to a pinned, well-formed download.

No network: `snapshot_download` is replaced by a stub, and the GitHub URLs are only built.
"""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "release"))

from hand_release import hub, inference  # noqa: E402


@pytest.mark.parametrize("name", sorted(hub.MODELS))
def test_every_model_has_a_pinned_checksum_and_a_release_url(name):
    m = hub.MODELS[name]
    assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"])
    assert m["pages"] in (1, 2, 3)
    url = hub._release(name) + name + ".zip"
    assert url.startswith("https://github.com/MHHamdan/Faster-HAND/releases/download/v1.")


def test_mixed_page_models_are_variable_page_and_on_their_own_release():
    mixed = [n for n in hub.MODELS if n.startswith("hand-read2016-mixed-page-")]
    assert sorted(mixed) == ["hand-read2016-mixed-page-s0", "hand-read2016-mixed-page-s1",
                             "hand-read2016-mixed-page-s2"]
    for n in mixed:
        assert hub.MODELS[n]["variable_pages"] and hub.MODELS[n]["tag"] == "v1.2.0"
    assert "tag" not in hub.MODELS["hand-read2016-page"]        # the v1.1.0 assets stay where they are


def test_revision_reaches_snapshot_download(monkeypatch):
    seen = {}

    def fake_snapshot_download(repo_id, revision=None, allow_patterns=None):
        seen.update(repo_id=repo_id, revision=revision)
        raise RuntimeError("stop after resolution")

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    with pytest.raises(RuntimeError, match="stop after resolution"):
        inference.HANDRecognizer.from_pretrained("MHamdan/hand-read2016-mixed-page", device="cpu",
                                                 revision="seed-0")
    assert seen == {"repo_id": "MHamdan/hand-read2016-mixed-page", "revision": "seed-0"}
