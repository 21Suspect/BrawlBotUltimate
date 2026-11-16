"""Misst Auflösung und Bildrate des Streams (15 s). Start: .venv/bin/python tools/measure.py"""
import sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src'))
import iphone_stream as ip
n=[0];dims=set();ts=[]
def on_frame(buf,w,h,lat):
    ip.cf.CFRelease(buf);n[0]+=1;dims.add((w,h));ts.append(time.monotonic())
s=ip.PhoneStream(on_frame);s.start()
time.sleep(9);s.stats();a=time.monotonic();n0=n[0]
time.sleep(15);b=time.monotonic();m=n[0]-n0
g=sorted(y-x for x,y in zip(ts,ts[1:]) if x>=a)
print(f"size={'default':>10} dims={sorted(dims)} transport={s.transport} fps={m/(b-a):.1f} gap_med={g[len(g)//2]*1000:.0f}ms p95={g[int(len(g)*.95)]*1000:.0f}ms" if g else f"NO FRAMES msg={s.message}",flush=True)
st=s.stats();print(f"   network: {st['mbps']:.1f} Mbit/s, longest gap {st['max_gap_ms']:.0f} ms, gaps>33ms {st['slow']}, stall restarts {st['stalls']}",flush=True)
s.close()
