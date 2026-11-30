"""Shared seed registry and historical result lookup."""
import json, re, secrets
from pathlib import Path

def resolve_seeds(work, tag, count):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag) or not 1 <= count <= 100:
        raise ValueError("Invalid campaign or seed count")
    path = Path(work)/"manifests"/"seed_sets"/(tag+".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        used = set()
        for p in (Path(work)/"results").rglob("pct*_seed*"):
            m = re.fullmatch(r"pct\d+_seed(\d+)", p.name)
            if m: used.add(int(m[1]))
        for p in path.parent.glob("*.json"):
            used.update(json.loads(p.read_text())["seeds"])
        rng=secrets.SystemRandom(); seeds=[]
        while len(seeds)<count:
            s=rng.randrange(1, 2_000_000_000)
            if s not in used: seeds.append(s); used.add(s)
        try:
            with path.open("x", encoding="utf-8") as f:
                json.dump(dict(run_tag=tag,seed_count=count,seeds=seeds),f,indent=2)
        except FileExistsError: pass
    d=json.loads(path.read_text(encoding="utf-8")); seeds=d["seeds"]
    if d["run_tag"]!=tag or d["seed_count"]!=count or len(seeds)!=count or len(set(seeds))!=count:
        raise ValueError(f"Seed registry mismatch: {path}")
    return seeds

def historical_run(work,pct,seed):
    base=Path(work)/"results"/"whole_dinov2_vitb14"
    name=f"pct{pct:02d}_seed{seed}"
    found=[p for p in [base/name,base/"auto7_20261118"/name] if p.is_dir()]
    if len(found)!=1: raise ValueError(f"Expected one historical run for {name}: {found}")
    return found[0]

def historical_seeds(work):
    base=Path(work)/"results"/"whole_dinov2_vitb14"
    return sorted({int(p.name.split("seed")[-1]) for b in (base,base/"auto7_20261118") for p in b.glob("pct*_seed*") if p.is_dir()})

def selected_seeds(cfg, explicit=None, historical=False):
    work=cfg["paths"]["work_dir"]; exp=cfg["experiments"]
    seeds=historical_seeds(work) if historical else resolve_seeds(work,exp["run_tag"],int(exp["seed_count"]))
    if explicit is not None and (len(set(explicit))!=len(explicit) or not set(explicit)<=set(seeds)):
        raise ValueError("Requested seeds not in selected campaign")
    return seeds if explicit is None else explicit

def source_run(cfg,pct,seed,historical=False):
    work=Path(cfg["paths"]["work_dir"])
    if historical: return historical_run(work,pct,seed)
    return work/"results"/"whole_dinov2_vitb14"/cfg["experiments"]["run_tag"]/f"pct{pct:02d}_seed{seed}"
