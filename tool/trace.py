# Reads a Flashbang trace (flashbang --trace run.csv) or a UI snapshot (snap/*.csv) and prints what happened (TUNING.md).
#   python tool/trace.py summary  run.csv [--from S] [--to S]   lanes busy, job kinds, steps and tokens, the longest spans
#   python tool/trace.py steps    run.csv [--n 30]              per step: wave, tokens, each stage's span and busy time
#   python tool/trace.py layers   run.csv [--decode|--prefill]  per layer: mean job times on each GPU, the wait before combine
#   python tool/trace.py kinds    run.csv                       per job kind and lane group: count, total, p50, p90, p99
#   python tool/trace.py perfetto run.csv out.json              Chrome trace JSON for https://ui.perfetto.dev
import argparse, collections, json, re, statistics, sys

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["summary", "steps", "layers", "kinds", "perfetto"])
ap.add_argument("trace")
ap.add_argument("out", nargs="?")
ap.add_argument("--from", dest="t_from", type=float, help="seconds into the run")
ap.add_argument("--to", dest="t_to", type=float)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--decode", action="store_true", help="layers: steps without prompt tokens only")
ap.add_argument("--prefill", action="store_true", help="layers: steps with prompt tokens only")
a = ap.parse_args()

EV = collections.namedtuple("EV", "t dur lane kind layer step n")
ev, steps, seqs, gpus, t0_ns = [], {}, [], [], None
for line in open(a.trace, encoding="utf-8"):
    if line.startswith("#step "):
        j = json.loads(line[6:])
        steps[j["id"]] = j
    elif line.startswith("#seq "):
        seqs.append(json.loads(line[5:]))
    elif line.startswith("# t0_ns:"):
        t0_ns = int(line.split()[2])
    elif line.startswith("# ") and not ev:   # the lanes, the GPUs in the pipeline's order
        gpus += [g for g in re.findall(r"\b(gpu\d+)\.compute", line) if g not in gpus]
    elif line[0].isdigit() or line[0] == "-":
        t, d, lane, kind, layer, step, n = line.rstrip("\n").split(",")
        ev.append(EV(int(t), int(d), lane, kind, int(layer) if layer else -1, int(step), int(n) if n else 0))
if a.t_from is not None: ev = [e for e in ev if e.t >= a.t_from * 1e6]
if a.t_to is not None: ev = [e for e in ev if e.t < a.t_to * 1e6]
if not ev: sys.exit("no events")
group = lambda lane: lane.split(".")[0] if not lane.startswith("gpu") else lane   # gpu0.compute stays, cpu.w3 -> cpu
by_step = collections.defaultdict(list)
for e in ev:
    by_step[e.step].append(e)
pct = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]


def summary():
    t_end = max(e.t + e.dur for e in ev)
    t_beg = min(e.t for e in ev)
    st = [e for e in ev if e.kind == "step"]
    run0, run1 = (min(e.t for e in st), max(e.t + e.dur for e in st)) if st else (t_beg, t_end)
    load = [e for e in ev if e.kind == "load" and e.lane.startswith("io")]
    print(f"trace: {(t_end - t_beg) / 1e6:.2f} s, {len(ev)} spans" + (f"; loading until {max(e.t + e.dur for e in load) / 1e6:.2f} s" if load else ""))
    if st:
        tok = sum(steps[e.step]["T"] for e in st if e.step in steps)
        pre = sum(steps[e.step]["pre"] for e in st if e.step in steps)
        durs = sorted(e.dur for e in st)
        print(f"steps: {len(st)} in {(run1 - run0) / 1e6:.2f} s ({len(st) / ((run1 - run0) / 1e6):.1f}/s), {tok} tokens ({pre} prompt); "
              f"step {statistics.median(durs) / 1e3:.1f} ms median, {pct(durs, 0.9) / 1e3:.1f} ms p90")
    gen = sum(s.get("gen", 0) for s in seqs if s["ev"] == "done")
    if gen: print(f"sequences: {sum(1 for s in seqs if s['ev'] == 'admit')} admitted, {gen} tokens generated")
    span = (run1 - run0) or 1
    busy = collections.Counter()
    for e in ev:
        if run0 <= e.t < run1 and e.kind != "step": busy[e.lane] += min(e.t + e.dur, run1) - e.t
    print(f"\nlane busy over the steps ({span / 1e6:.2f} s):")
    for lane, b in sorted(busy.items(), key=lambda x: (group(x[0]), x[0])):
        print(f"  {lane:<14} {100 * b / span:5.1f}%")
    kinds()
    print("\nlongest spans:")
    for e in sorted((e for e in ev if e.kind != "step"), key=lambda e: -e.dur)[:10]:
        print(f"  {e.dur / 1e3:9.2f} ms  {e.kind:<8} L{e.layer:<3} {e.lane:<14} step {e.step} at {e.t / 1e6:.3f} s")


def kinds():
    k = collections.defaultdict(list)
    for e in ev:
        if e.kind != "step": k[(e.kind, group(e.lane))].append(e.dur)
    print(f"\n{'kind':<9} {'lanes':<14} {'count':>7} {'total ms':>10} {'p50 us':>8} {'p90 us':>8} {'p99 us':>8}")
    for (kind, g), v in sorted(k.items(), key=lambda x: -sum(x[1])):
        v.sort()
        print(f"{kind:<9} {g:<14} {len(v):>7} {sum(v) / 1e3:>10.1f} {pct(v, 0.5):>8} {pct(v, 0.9):>8} {pct(v, 0.99):>8}")


def stage_span(x, gpu):
    y = [e for e in x if e.lane == gpu + ".compute" and e.kind != "head"]
    return (min(e.t for e in y), max(e.t + e.dur for e in y), sum(e.dur for e in y)) if y else None


def steps_cmd():
    print(f"{'step':>6} {'wave':>4} {'T':>4} {'prompt':>6} {'seqs':>4} {'start s':>9} {'ms':>7}" + "".join(f" | {g + ' span':>13} {'busy':>6}" for g in gpus) + f" | {'cpu ms':>7}")
    shown = 0
    for s in sorted(by_step):
        x = by_step[s]
        st = next((e for e in x if e.kind == "step"), None)
        if not st: continue
        j = steps.get(s, {})
        row = f"{s:>6} {st.lane[-1]:>4} {j.get('T', st.n):>4} {j.get('pre', ''):>6} {len(j.get('seg', [])):>4} {st.t / 1e6:>9.3f} {st.dur / 1e3:>7.1f}"
        for g in gpus:
            sp = stage_span(x, g)
            row += f" | {(sp[0] - st.t) / 1e3:>5.1f}..{(sp[1] - st.t) / 1e3:>6.1f} {sp[2] / 1e3:>6.1f}" if sp else " |" + " " * 21
        row += f" | {sum(e.dur for e in x if e.lane.startswith('cpu')) / 1e3:>7.1f}"
        print(row)
        shown += 1
        if shown >= a.n: break


def layers():
    acc = collections.defaultdict(list)
    for s, x in by_step.items():
        j = steps.get(s)
        if j and ((a.decode and j["pre"]) or (a.prefill and not j["pre"])): continue
        per = collections.defaultdict(dict)
        for e in x:
            if e.layer >= 0 and e.lane.endswith(".compute"): per[e.layer][e.kind] = e
        for l, d in per.items():
            for k, e in d.items():
                acc[(l, k)].append(e.dur)
            pre = d.get("experts") or d.get("route")
            if pre and "combine" in d: acc[(l, "wait")].append(d["combine"].t - (pre.t + pre.dur))
    mixers = [k for k in ("qsa", "attention", "layer") if any(kk == k for _, kk in acc)]   # the model names its mixer
    ks = ["gdn", *mixers, "route", "experts", "wait", "combine"]
    print(f"{'layer':>5} " + " ".join(f"{k:>9}" for k in ks) + "   (mean us; wait = idle GPU before the combine: the CPU leg)")
    for l in sorted({l for l, _ in acc}):
        print(f"{l:>5} " + " ".join(f"{statistics.mean(acc[(l, k)]):>9.1f}" if acc.get((l, k)) else " " * 9 for k in ks))


def perfetto():
    out, tids = [], {}
    for e in ev:
        tid = tids.setdefault(e.lane, len(tids) + 1)
        name = e.kind if e.layer < 0 else f"{e.kind} {e.layer}"
        args = {"step": e.step}
        if e.n: args["n"] = e.n
        if e.step in steps and e.kind == "step": args.update(T=steps[e.step]["T"], prompt=steps[e.step]["pre"], seqs=len(steps[e.step]["seg"]))
        out.append({"name": name, "ph": "X", "ts": e.t, "dur": max(e.dur, 1), "pid": 1, "tid": tid, "args": args})
    out += [{"name": "thread_name", "ph": "M", "pid": 1, "tid": t, "args": {"name": lane}} for lane, t in tids.items()]
    out += [{"name": "thread_sort_index", "ph": "M", "pid": 1, "tid": t, "args": {"sort_index": t}} for t in tids.values()]
    json.dump({"traceEvents": out, "displayTimeUnit": "ms"}, open(a.out or "trace.json", "w"))
    print(f"wrote {a.out or 'trace.json'}: {len(out)} events; open it in https://ui.perfetto.dev")


{"summary": summary, "steps": steps_cmd, "layers": layers, "kinds": kinds, "perfetto": perfetto}[a.cmd]()
