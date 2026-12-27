"""Run pytest in parallel shards: ``python tools/ptest.py [-j N] [pytest args]``.

Collects the test ids once, deals them round-robin to N processes and gives
each cpu_count / N threads, so the machine is filled but not oversubscribed.
Exit status 0 only if every shard passed and every collected test ran.
"""

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

args = sys.argv[1:]
n = 6
if "-j" in args:
    i = args.index("-j")
    n = int(args[i + 1])
    del args[i:i + 2]
args = args or ["tests"]
t0 = time.time()
env = dict(os.environ)
env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/frame_analytics_bench/inductor"))
threads = str(max(1, (os.cpu_count() or 1) // n))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    env[k] = threads
col = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
                     capture_output=True, text=True, env=env)
ids = [ln for ln in col.stdout.splitlines() if "::" in ln and not ln.startswith(("ERROR", " "))]
if not ids:
    print(col.stdout[-3000:], col.stderr[-3000:])
    sys.exit(2)
opts = [a for a in args if a.startswith("-") and a not in ("-k", "-m")]
shards = [ids[i::n] for i in range(n) if ids[i::n]]
tmp = tempfile.TemporaryDirectory()        # the ids go through files: Windows limits a command line
lists = [Path(tmp.name) / f"{i}.txt" for i in range(len(shards))]
for f, s in zip(lists, shards):
    f.write_text("\n".join(s), encoding="utf-8")
procs = [subprocess.Popen([sys.executable, "-m", "pytest", "-q", "--no-header", "-p",
                           "no:cacheprovider", *opts, f"@{f}"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
         for f in lists]
tot: dict = {}
bad = bool(col.returncode)
for p in procs:
    out, _ = p.communicate()
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    for c, w in re.findall(r"(\d+) (passed|failed|skipped|error|xfailed|xpassed)", tail):
        tot[w] = tot.get(w, 0) + int(c)
    if p.returncode:
        bad = True
        k = out.find("= FAILURES")
        print(out[k if k >= 0 else 0:][-12000:])
ran = sum(tot.values())
print(f"{', '.join(f'{v} {k}' for k, v in tot.items())} of {len(ids)} collected, "
      f"{len(shards)} shards x {threads} threads, {time.time() - t0:.0f}s")
sys.exit(1 if bad or ran < len(ids) else 0)
