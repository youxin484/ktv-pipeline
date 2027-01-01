"""Actual offline MMS_FA baseline forced alignment for an authorized dry WAV and known text."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path); p.add_argument("text", type=Path)
    p.add_argument("--language", default="zh"); p.add_argument("--outdir", type=Path, default=Path("output"))
    p.add_argument("--font", default="SimHei")
    a=p.parse_args()
    import torch
    from ja_ctc import align_lyrics
    from ktv_pipeline import read_wav_mono, build_ass, validate_ass_invariants
    from supplied_timing import write_lrc
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    def no_download(*args, **kwargs):
        raise RuntimeError("MMS_FA cache missing; obtain authorized upstream model separately.")
    torch.hub.download_url_to_file = no_download
    lines=[s.strip() for s in a.text.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not lines: p.error("text is empty")
    samples, rate=read_wav_mono(a.wav)
    duration=len(samples)/rate
    entries=align_lyrics([{"text":s,"trans":"","lrc_start":None} for s in lines], a.wav, [],
                         read_wav=read_wav_mono, device="cpu", log=print, language=a.language, checkpoint=None)
    ass=build_ass(entries,mode="alternating",font=a.font,font_size=68,lead=1.2,title="Local alignment",duration=duration)
    validate_ass_invariants(entries,ass)
    a.outdir.mkdir(parents=True,exist_ok=True)
    (a.outdir/"automatic.ass").write_text(ass,encoding="utf-8-sig")
    write_lrc(entries,a.outdir/"automatic.lrc")
    (a.outdir/"automatic_timeline.json").write_text(json.dumps({"duration_s":duration,"source":"MMS_FA baseline CTC; no supplied timings","entries":entries},ensure_ascii=False,indent=2),encoding="utf-8")
if __name__ == "__main__": main()
