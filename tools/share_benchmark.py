#!/usr/bin/env python3
"""share_benchmark.py 1.0.1 - measures a running engine and writes one JSON file you can send as a benchmark report.

share_benchmark.py URL --name YOUR_NAME --model "Qwen4-35B-A3B Q8_0" [--config CONFIG.json] [--engine "oce 0.2.0"] [--bench RESULT.json]
                   [--experts PICKS.bin [--layers 40]] [--note TEXT] [--out benchmarks/community]

It sends NOTHING over the network, apart from the requests to URL. The file holds: the cards (name, memory, PCIe link, power limit, driver),
the speeds, the settings of the configuration (paths, host names and IP addresses taken out), and the name you give. No text of any prompt or answer.
--bench: takes an existing result of tools/bench_speed.py instead of measuring again (it takes 5 to 15 minutes).
--experts: off unless you ask. Adds how many times each expert of each layer was picked, from the file of Q4E_SELDUMP. Totals only: no
order, no positions, no text. Totals still say something about what you used the model for: record a session you are happy to share."""
import argparse, datetime, json, pathlib, re, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
KEEP = ("prompt", "gen", "ttft", "write", "read", "valid", "error")


def cards():
    f = "index,name,memory.total,pcie.link.gen.max,pcie.link.width.current,power.limit,driver_version"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        return [{"error": f"nvidia-smi: {type(e).__name__}"}]
    return [dict(zip(f.split(","), (x.strip() for x in l.split(",")))) for l in out.strip().splitlines()]


def no_paths(x):
    """A configuration without folders: /data/models/a.gguf becomes a.gguf; tokens, keys and hosts are left out, an IPv4 address becomes IP."""
    if isinstance(x, dict):
        return {k: no_paths(v) for k, v in x.items() if not re.search(r"token(?!izer)|key|secret|password|host", k, re.I)}
    if isinstance(x, list): return [no_paths(v) for v in x]
    if isinstance(x, str): x = re.sub(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])", "IP", re.sub(r"\w+://\S*", "URL", x)); return re.sub(r"(?:(?<=[\s=,;:])|^)(?:[A-Za-z]:|~|\.{1,2})?(?:[/\\][^/\\\s,:;]+)*[/\\]([^/\\\s,:;]*)", r"\1", x)
    return x


def expert_counts(path, layers):
    sys.path.insert(0, str(HERE / "expert_routes"))
    import numpy as np
    from routes_place import NEXP, records
    n, rows = np.zeros((layers, NEXP), np.int64), 0
    for h, picks, _ in records(path, layers):
        for il in range(layers): n[il] += np.bincount(np.asarray(picks[il]).ravel(), minlength=NEXP)
        rows += int(h["T"])
    return {"tokens": rows, "picks": n.tolist()}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("url", nargs="?"); a.add_argument("--name", required=True); a.add_argument("--model", required=True)
    a.add_argument("--config"); a.add_argument("--engine"); a.add_argument("--bench"); a.add_argument("--experts")
    a.add_argument("--layers", type=int, default=40); a.add_argument("--note", default=""); a.add_argument("--out", default=str(HERE.parent / "benchmarks/community"))
    o = a.parse_args()
    if not o.url and not o.bench: a.error("give the URL of the engine, or --bench FILE")
    bench = o.bench
    if not bench:
        bench = str(pathlib.Path(tempfile.mkdtemp()) / "bench.json")
        subprocess.run([sys.executable, str(HERE / "bench_speed.py"), o.url, bench], check=True)
    runs = {k: {f: v[f] for f in KEEP if v.get(f) is not None} for k, v in json.load(open(bench)).items()}
    ver = HERE.parent / "VERSION"
    day = datetime.date.today().isoformat()
    r = {"format": 1, "date": day, "name": o.name, "model": o.model, "engine": o.engine or f"oce-pascal-llm-engine {ver.read_text().strip() if ver.exists() else '?'}",
         "cards": cards(), "config": no_paths(json.load(open(o.config))) if o.config else None, "note": o.note, "runs": runs}
    if o.experts: r["experts"] = expert_counts(o.experts, o.layers)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{o.name} {o.model}".lower()).strip("-")
    p = pathlib.Path(o.out); p.mkdir(parents=True, exist_ok=True); p = p / f"{day}-{slug}.json"
    p.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
    print(f"written: {p}\nRead it before you send it. Then open a pull request that adds it to benchmarks/community, or attach it to an issue.")


if __name__ == "__main__": main()
