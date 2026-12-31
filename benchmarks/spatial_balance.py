"""Run in a disposable sandbox. Usage: python benchmark.py BASE_BALANCE.py CANDIDATE_BALANCE.py"""
import hashlib
import pathlib
import platform
import runpy
import sys
import time

import numpy as np


def read(path):
    digest = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    print(f"sha256={digest} {path}")
    return runpy.run_path(path)["spatial_balance"]


base, candidate = [read(path) for path in sys.argv[1:]]
print(f"python={platform.python_version()} numpy={np.__version__} host={platform.platform()}")
rng = np.random.default_rng(42)
failures = []


def check(p, x, selected, chunk):
    with np.errstate(all="ignore"):
        a = base(p, x, selected, chunk=chunk)
        b = candidate(p, x, selected, chunk=chunk)
    assert a == b or (np.isnan(a) and np.isnan(b)), (a, b, chunk)
    return a


def correctness():
    for i in range(240):
        n = int(rng.integers(512, 1320))
        m = int(rng.integers(128, 256))
        p = rng.random(n)
        x = rng.normal(size=n)
        s = rng.choice(n, m, replace=False)
        mode = i % 12
        if mode == 0:
            x += 1e9
        elif mode == 1:
            x = rng.integers(-80, 80, n).astype(float)
        elif mode == 2:
            x *= 1e-162
        elif mode == 3:
            x *= 1e156
        elif mode == 4:
            x[:32] = 1e20
            x[s] = np.arange(m)
        elif mode == 5:
            x.fill(2)
        elif mode == 6:
            x[0] = np.nan
        elif mode == 7:
            x[s[0]] = np.inf
        elif mode == 8:
            s = rng.integers(0, n, size=m)
        elif mode == 9:
            x *= np.exp2(rng.uniform(-1020, 1020, n))
        elif mode == 10:
            x = x[:, None]
        if i % 5 == 0:
            s = np.isin(np.arange(n), s)
        for chunk in (171, 512, 731, 4096):
            check(p, x, s, chunk)
    print("960 matched cases")
    extra = np.random.default_rng(12)
    for dim in (0, 1, 2, 3, 4, 8, 12):
        for offset in (0, 1e9):
            x = extra.normal(size=(257, dim)) + offset
            p = extra.random(len(x))
            s = extra.permutation(len(x))[:50]
            for chunk in (1, 31, 256, 4096):
                check(p, x, s, chunk)
    print("56 matched dense cases")


def elapsed(fn, p, x, selected, chunk, reps):
    start = time.perf_counter_ns()
    for _ in range(reps):
        fn(p, x, selected, chunk=chunk)
    return (time.perf_counter_ns() - start) / reps / 1e6


def trial(name, n, m, dim, chunk, reps, speed):
    p = rng.random(n)
    x = rng.normal(size=(n, dim))
    s = rng.choice(n, m, replace=False)
    if name == "rounded":
        x.fill(1e20)
        x[s, 0] = np.arange(m)
    if name == "tied":
        x = np.round(x * 100) + 1e9
    score = check(p, x, s, chunk)
    pairs = []
    for i in range(11):
        order = [base, candidate] if i % 2 == 0 else [candidate, base]
        values = [elapsed(fn, p, x, s, chunk, reps) for fn in order]
        a, b = values if i % 2 == 0 else values[::-1]
        print(f"pair,{name},{n},{m},{dim},{chunk},{reps},{i},{a:.9f},{b:.9f},{score:.16g}")
        pairs.append([a, b])
    x, y = np.array(pairs).T
    q1, median, q3 = np.percentile(x / y, [25, 50, 75])
    ok = median >= 1.5 if speed else np.median(y) <= 1.10 * np.median(x)
    if not ok:
        failures.append(name)
    print(f"summary {name} {np.median(x):.6f} {np.median(y):.6f} {median:.3f} "
          f"[{q1:.3f},{q3:.3f}] {'pass' if ok else 'fail'}")


correctness()
print("pair,case,N,m,dim,chunk,reps,pair_index,base_ms,candidate_ms,score")
trial("tiny", 64, 8, 1, 4096, 1000, False)
trial("few", 2000, 32, 1, 4096, 80, False)
trial("short-block", 4096, 128, 1, 128, 10, False)
trial("plane", 4096, 128, 2, 4096, 5, False)
trial("rounded", 4096, 256, 1, 4096, 3, False)
trial("threshold", 512, 128, 1, 512, 80, True)
trial("tied", 5001, 256, 1, 1024, 5, True)
trial("line", 20000, 512, 1, 4096, 1, True)
trial("large", 50000, 1024, 1, 4096, 1, True)
if failures:
    raise SystemExit("Timing limits missed: " + ", ".join(failures))
