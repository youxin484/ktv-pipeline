"""Local authorized-media FIFO: one subprocess at a time, no account or bot integration."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
def run_jobs(jobs, outdir, timeout, *, python=sys.executable, runner=subprocess.run):
    pipeline=Path(__file__).resolve().parents[1]/"ktv_pipeline.py"
    results=[]
    for i, job in enumerate(jobs, 1):
        try:
            video=Path(job["video"]).resolve(); lyrics=Path(job["lyrics"]).resolve()
            if not video.is_file() or not lyrics.is_file():
                raise ValueError("local media and text must exist")
            dest=Path(outdir)/f"job_{i:04d}"
            cmd=[python,str(pipeline),"--video",str(video),"--lyrics",str(lyrics),"--offline-text","--asr-device","cpu","--video-encoder","x264","--outdir",str(dest)]
            result=runner(cmd,timeout=timeout,check=False)
            results.append({"job":i,"status":"ok" if result.returncode==0 else "failed","exit_code":result.returncode})
        except subprocess.TimeoutExpired:
            results.append({"job":i,"status":"timeout"})
        except (OSError,ValueError,KeyError,TypeError):
            results.append({"job":i,"status":"invalid_or_unavailable"})
    return results
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs",type=Path,help='JSON array of {"video":"local.mp4","lyrics":"local.txt"}')
    p.add_argument("--outdir",type=Path,default=Path("output/queue"))
    p.add_argument("--timeout",type=int,default=1800)
    args=p.parse_args()
    if args.timeout<=0: p.error("timeout must be positive")
    jobs=json.loads(args.jobs.read_text(encoding="utf-8-sig"))
    if not isinstance(jobs,list): p.error("jobs must be a JSON array")
    reports=run_jobs(jobs,args.outdir,args.timeout)
    print(json.dumps(reports,ensure_ascii=False))
    return int(any(x["status"]!="ok" for x in reports))
if __name__=="__main__": raise SystemExit(main())
