import pytest

from omni_embed_fastpath.instrument import StageRecorder
from omni_embed_fastpath.pipelines.base import get_pipeline, list_pipelines, register


def test_unknown_stage_rejected():
    with pytest.raises(ValueError), StageRecorder().range("my_stage"):
        pass


def test_records_only_when_sync_timing_enabled():
    r = StageRecorder(sync_timing=False)
    with r.range("llm"):
        pass
    assert r.records == []
    r.sync_timing = True
    with r.range("llm"):
        pass
    with r.range("vit"):
        pass
    assert [n for n, _ in r.records] == ["llm", "vit"] and set(r.totals()) == {"llm", "vit"}


def test_registry_rejects_duplicates_and_unknown():
    assert "baseline" in list_pipelines()
    with pytest.raises(KeyError):
        get_pipeline("nope")
    with pytest.raises(ValueError):
        @register("baseline")
        class Dup(get_pipeline("baseline").__mro__[1]):
            pass
