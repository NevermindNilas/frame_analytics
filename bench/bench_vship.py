"""frame_analytics against vship (https://codeberg.org/Line-fr/Vship), on CUDA.

    python bench/bench_vship.py /path/to/libvship.so host
    python bench/bench_vship.py /path/to/libvship.so device    # needs the change below

Both score the same planar uint8 sRGB frames. ``host``: frames in pinned host
memory, upload included, vship's normal use. ``device``: frames already on the
GPU; for that build vship with cudaMemcpyDefault instead of
cudaMemcpyHostToDevice in hipMemcpyHtoDAsync (src/HIP/util/preprocessor.hpp).
"threads": callers in parallel, each with its own vship handler or CUDA stream.

With many threads Python holds vship's SSIMULACRA 2 back (800 against 1,190 frames a
second at 1080p): for its best throughput run its own test/speedtest.cpp with -g 8
to 16. With one thread the two agree. The ColorVideoVDP clip is one ordered stream;
that test passes 0 fps, which scores single images, so set 24 there.
"""
import ctypes as C, statistics as st, sys, threading, time
import torch
import frame_analytics as fa

lib = C.CDLL(sys.argv[1]); WHERE = sys.argv[2]
SIZES = [tuple(map(int, s.split("x"))) for s in (sys.argv[3] if len(sys.argv) > 3 else "1080x1920,2160x3840").split(",")]
THREADS = (1, 2, 3, 4, 6)
SECS = 0.6; REPS = 3; NF = 8
i32, i64 = C.c_int32, C.c_int64
class Color(C.Structure):
    _fields_ = [("w", i64), ("h", i64), ("tw", i64), ("th", i64), ("sample", i32), ("range", i32), ("sub", i32 * 2),
                ("loc", i32), ("fam", i32), ("mat", i32), ("trc", i32), ("prim", i32), ("crop", i32 * 4)]
class ISsim(C.Structure): _fields_ = [("t", i32), ("a", Color), ("b", Color), ("gpu", i32)]
class IBut(C.Structure): _fields_ = [("t", i32), ("a", Color), ("b", Color), ("q", i32), ("nits", C.c_float), ("gpu", i32)]
class ICv(C.Structure): _fields_ = [("t", i32), ("a", Color), ("b", Color), ("fps", C.c_float), ("resize", C.c_bool),
                                     ("model", C.c_char_p), ("json", C.c_char_p), ("gpu", i32)]
class SSsim(C.Structure): _fields_ = [("t", i32), ("score", C.c_double)]
class SBut(C.Structure): _fields_ = [("t", i32), ("nq", C.c_double), ("n3", C.c_double), ("ninf", C.c_double), ("d", C.c_void_p), ("s", i64)]
class SCv(C.Structure): _fields_ = [("t", i32), ("score", C.c_double), ("d", C.c_void_p), ("s", i64)]
P3, L3 = C.c_void_p * 3, i64 * 3

def ck(e):
    if e:
        b = C.create_string_buffer(1024); lib.Vship_GetDetailedLastError(b, 1024); raise RuntimeError(f"vship {e}: {b.value.decode()}")

class Vship:
    def __init__(self, metric, h, w):
        c = Color(w, h, -1, -1, 2, 1, (i32 * 2)(0, 0), 0, 1, 0, 13, 1, (i32 * 4)(0, 0, 0, 0))
        init = {"ssimulacra2": lambda: ISsim(1, c, c, 0), "butteraugli": lambda: IBut(2, c, c, 2, 80.0, 0),
                "cvvdp clip": lambda: ICv(3, c, c, 24.0, False, b"standard_fhd", None, 0)}[metric]()
        self.h = C.c_void_p(); ck(lib.Vship_InitHandler(C.byref(self.h), C.byref(init)))
        self.s = {"ssimulacra2": SSsim(4), "butteraugli": SBut(5), "cvvdp clip": SCv(6)}[metric]
        self.line = L3(w, w, w); self.step = h * w
    def __call__(self, x, y):
        p, q = x.data_ptr(), y.data_ptr(); n = self.step
        ck(lib.Vship_ComputeHandler(self.h, C.byref(self.s), P3(p, p + n, p + 2 * n), P3(q, q + n, q + 2 * n), self.line, self.line))
        return self.s.ninf if hasattr(self.s, "ninf") else self.s.score
    def free(self): ck(lib.Vship_FreeHandler(self.h))
lib.Vship_ComputeHandler.argtypes = [C.c_void_p, C.c_void_p, P3, P3, L3, L3]; lib.Vship_FreeHandler.argtypes = [C.c_void_p]

class Ours:
    def __init__(self, metric, h, w):
        self.stream = torch.cuda.Stream(); self.buf = torch.empty(2, 1, 3, h, w, dtype=torch.uint8, device="cuda")
        self.m = metric; self.cv = fa.CVVDP(fps=24, display="standard_fhd") if metric == "cvvdp clip" else None
    def __call__(self, x, y):
        with torch.cuda.stream(self.stream):
            if not x.is_cuda:
                x = self.buf[0].copy_(x, non_blocking=True); y = self.buf[1].copy_(y, non_blocking=True)
            if self.cv is not None:
                self.cv.update(x, y); return float(self.cv.compute())
            return float(getattr(fa, self.m)(x, y))
    def free(self): pass

def frames(h, w):
    g = torch.Generator("cuda").manual_seed(1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device="cuda"), torch.linspace(0, 1, w, device="cuda"), indexing="ij")
    out = []
    for i in range(NF):
        ph = torch.arange(3, device="cuda").view(3, 1, 1) + 0.4 * i
        x = .5 + .3 * torch.sin(14 * xx + 6 * yy + ph) + .1 * torch.sin(190 * xx * yy + ph) + .05 * torch.randn(3, h, w, generator=g, device="cuda")
        y = torch.nn.functional.avg_pool2d(x[None], 3, 1, 1)[0] + .01 * torch.randn(3, h, w, generator=g, device="cuda")
        out.append(tuple((t.clamp(0, 1) * 255).round().to(torch.uint8)[None].contiguous() for t in (x, y)))
    return out if WHERE == "device" else [tuple(t.cpu().pin_memory() for t in p) for p in out]

def fps(cls, metric, fr, h, w, n):
    objs = [cls(metric, h, w) for _ in range(n)]
    for o in objs:
        for x, y in fr[:4]: o(x, y)
    rates = []
    for _ in range(REPS):
        cnt = [0] * n; go = threading.Barrier(n + 1); stop = [0.0]
        def run(k):
            go.wait(); i = k
            while time.perf_counter() < stop[0]: objs[k](*fr[i % NF]); i += 1; cnt[k] += 1
        ts = [threading.Thread(target=run, args=(k,)) for k in range(n)]
        for t in ts: t.start()
        t0 = time.perf_counter(); stop[0] = t0 + SECS; go.wait()
        for t in ts: t.join()
        rates.append(sum(cnt) / (time.perf_counter() - t0))
    for o in objs: o.free()
    return st.median(rates)

if __name__ == "__main__":
    print(f"frames: {WHERE}; frames per second")
    for h, w in SIZES:
        fr = frames(h, w)
        for metric in ("ssimulacra2", "butteraugli", "cvvdp clip"):
            sc = []
            for cls in (Ours, Vship):
                o = cls(metric, h, w); v = [o(x, y) for x, y in fr]; o.free(); sc.append(v[-1] if metric == "cvvdp clip" else sum(v) / NF)
            res = {}
            for n in THREADS:
                if metric == "cvvdp clip" and n > 1: continue       # one clip, in order
                res[n] = [fps(c, metric, fr, h, w, n) for c in (Ours, Vship)]
            best = [max(res[n][k] for n in res) for k in (0, 1)]
            print(f"{w}x{h} {metric:12s} scores {sc[0]:.4f} / {sc[1]:.4f} | 1 thread {res[1][0]:.0f} vs {res[1][1]:.0f} ({res[1][0]/res[1][1]:.2f}x)"
                  f" | best {best[0]:.0f} vs {best[1]:.0f} ({best[0]/best[1]:.2f}x) | " + " ".join(f"{n}:{a:.0f}/{b:.0f}" for n, (a, b) in res.items()), flush=True)
