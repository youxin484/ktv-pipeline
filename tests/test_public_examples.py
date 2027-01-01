import json, subprocess
from pathlib import Path
from types import SimpleNamespace
from supplied_timing import load_supplied_timings, write_lrc
import ktv_pipeline as kp
from examples.local_queue import run_jobs
import pytest

def test_supplied_timing_roundtrip(tmp_path):
    p=tmp_path/"cues.json"
    p.write_text(json.dumps({"duration_s":4,"entries":[{"text":"测试","start":1,"end":2,"chars":[[1,1.5],[1.5,2]]}]}),encoding="utf8")
    args=kp.build_parser().parse_args(["--timings",str(p),"--ass-only","--outdir",str(tmp_path/"out")])
    result=kp.render_supplied_timings(args)
    assert result["no_asr_or_network"] and result["alignment"]=="supplied_timing"
    out=tmp_path/"out"
    assert "[00:01.00]" in (out/"supplied.lrc").read_text(encoding="utf8")
    assert (out/"supplied.ass").is_file()
    assert json.loads((out/"supplied_timeline.json").read_text(encoding="utf8"))["entries"][0]["text"]=="测试"

def test_invalid_supplied_cue(tmp_path):
    p=tmp_path/"bad.json";p.write_text(json.dumps({"duration_s":1,"entries":[{"text":"坏","start":0,"end":2,"chars":[[0,2]]}]}),encoding="utf8")
    with pytest.raises(ValueError):load_supplied_timings(p)

def test_queue_sequential_and_timeout(tmp_path):
    video=tmp_path/"input.mp4"; lyrics=tmp_path/"input.txt";video.touch();lyrics.touch()
    calls=[]
    def fake(cmd, **kw):
        calls.append((cmd,kw))
        if len(calls)==1:raise subprocess.TimeoutExpired(cmd,kw["timeout"])
        return SimpleNamespace(returncode=0)
    jobs=[{"video":str(video),"lyrics":str(lyrics)}]*2
    results=run_jobs(jobs,tmp_path/"out",15,runner=fake)
    assert [a["status"] for a in results]==["timeout","ok"]
    assert len(calls)==2 and all("--upload" not in c[0] for c in calls)
