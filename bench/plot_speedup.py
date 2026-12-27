"""Draw figures/speedup.svg from results/perf_2026-12-27 (perf10x.py --ref records).

    python bench/plot_speedup.py
    rsvg-convert -z 2 bench/figures/speedup.svg -o bench/figures/speedup.png
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "speedup.svg"
CLIP = ["vmaf", "cambi", "xpsnr", "cvvdp_clip"]
RUNS = {}
for dev in ("cuda", "cpu"):
    for line in (HERE / f"results/perf_2026-12-27/{dev}.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["dtype"] == "u8" and "error" not in rec:
            RUNS[dev, rec["metric"], rec["shape"]] = rec
IMAGE = [k[1] for k in RUNS if k[0] == "cuda" and k[2] == "1x3x1080x1920"]

N=dict(psnr="PSNR",mse="MSE",l1="L1",charbonnier="Charbonnier",huber="Huber",ssim="SSIM",ms_ssim="MS-SSIM",gmsd="GMSD",gms="GMS",ms_gmsd="MS-GMSD",vifp="VIFp",iw_ssim="IW-SSIM",dss="DSS",nlpd="NLPD",fsim="FSIM",fsimc="FSIMc",srsim="SR-SIM",srsimc="SR-SIMc",vsi="VSI",mdsi="MDSI",haarpsi="HaarPSI",adm_like="ADM-like",psnr_hvs="PSNR-HVS",psnr_hvs_m="PSNR-HVS-M",ciede2000="CIEDE2000",scielab="S-CIELAB",flip="FLIP",lpips="LPIPS",ssimulacra2="SSIMULACRA 2",butteraugli="Butteraugli",cvvdp="ColorVideoVDP",vmaf="VMAF ¹",cambi="CAMBI ¹",xpsnr="XPSNR ¹",cvvdp_clip="ColorVideoVDP clip ¹")
R=[]
for k in IMAGE + CLIP:
    sh="8x3x1080x1920" if k in CLIP else "1x3x1080x1920"; v=[]; n0=8 if k in CLIP else 1
    for d in ("cuda","cpu"):
        r=RUNS[d,k,sh]; a,b=r["ref"],r["new"]; v.append((min(a["med_ms"]/b["med_ms"],a["min_ms"]/b["min_ms"]),n0*1e3/a["med_ms"],n0*1e3/b["med_ms"]))
    R.append((N[k],*v))
R.sort(key=lambda r:-r[1][0]); assert len(R)==35
def fp(v):
    if v<10: return f"{v:.1f}"
    q=10**max(0,len(str(int(v)))-3); return f"{round(v/q)*q:,}"
W,RH,T=1300,22,136; H=T+35*RH+74; px=[190,760]; pw=350; X=lambda p,v:p+v/80*pw
o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Inter" font-size="13"><rect width="100%" height="100%" fill="#ffffff"/>']
t=lambda x,y,s,f="#191919",a="start",z=13,w=400:o.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{f}" text-anchor="{a}" font-size="{z}" font-weight="{w}">{s}</text>')
t(24,38,"frame_analytics 0.11: how much faster than 0.10",z=22,w=600)
t(24,62,"Speedup on 1080p 8-bit input, RTX 3090 and i7-13700K (16 threads). Bars show the speedup, on the same scale in both panels.","#666666",z=14)
B=T+35*RH
for i,(p,c,name) in enumerate(zip(px,("#257de0","#f47230"),("CUDA","CPU"))):
    o.append(f'<rect x="{p}" y="88" width="12" height="12" rx="2" fill="{c}"/>'); t(p+20,99,name,z=15,w=600); t(p+430,T-12,"FPS before","#666666","end",12); t(p+500,T-12,"FPS now",a="end",z=12,w=600)
    for g in (0,20,40,60,80):
        o.append(f'<line x1="{X(p,g)}" x2="{X(p,g)}" y1="{T-6}" y2="{B}" stroke="{"#c2c2c2" if g==0 else "#e7e7e7"}"/>'); t(X(p,g),B+18,f"{g}×","#666666","middle",12)
    for j,r in enumerate(R):
        y=T+j*RH; v=r[i+1][0]; x=X(p,v); q=min(4,(x-p)/2)
        o.append(f'<path d="M{p},{y+3}H{x-q:.1f}q{q:.1f},0 {q:.1f},{q:.1f}V{y+RH-3-q:.1f}q0,{q:.1f} -{q:.1f},{q:.1f}H{p}z" fill="{c}"/>')
    for j,r in enumerate(R):
        v=r[i+1][0]; y=T+j*RH; x=X(p,v)+6
        t(x,y+15.5,f"{v:.0f}×" if v>=10 else f"{v:.1f}×",z=12)
        t(p+430,y+15.5,fp(r[i+1][1]),"#666666","end",12); t(p+500,y+15.5,fp(r[i+1][2]),a="end",z=12,w=600)
for j,r in enumerate(R): t(px[0]-10,T+j*RH+15.5,r[0],a="end")
t(24,H-18,"Sorted by CUDA speedup. FPS: frames scored per second, already decoded and in memory. ¹ 8 frames per call; all others one RGB pair per call. VMAF, CAMBI and XPSNR: luma only.","#666666",z=12)
o.append("</svg>"); OUT.write_text("\n".join(o), encoding="utf-8")
