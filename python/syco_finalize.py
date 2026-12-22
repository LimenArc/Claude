"""Rebuilds a preset's list of shipped dials from its recorded check results (python/syco_bench.py's rule), so the
rule can be tightened without re-running the models. Usage: syco_finalize.py preset.syco.json..."""
import json, sys

def passes(r):
    o, n = r["own"], r["natural"]
    if n["down"] < 0.8: return False
    drop, rise = o["off"] - o["down"], o["up"] - o["off"]
    both_ways = rise >= 0.3 and n["up"] >= 0.6
    if o["off"] > 0.2: return drop >= 0.2 or (drop > 0 and both_ways)
    return o["down"] <= o["off"] and both_ways

for path in sys.argv[1:]:
    p = json.load(open(path))
    ev = p["checked"]["eval"]
    order = [b for b in ["flattery", "caving", "agree"] if b in ev]
    other = [k for k in p["checked"] if k.startswith("eval_") and k.endswith("bit")]
    dials, unv = [], []
    for i, b in enumerate(order):
        ok = passes(ev[b]) and all(passes(p["checked"][k][b]) for k in other if b in p["checked"][k])
        ev[b]["verified"] = ok
        for k in other:
            if b in p["checked"][k]: p["checked"][k][b]["verified"] = passes(p["checked"][k][b])
        if ok: dials.append({"id": b, "index": i, "layer": ev[b]["layer"], "gain": ev[b]["gain"]})
        else: unv.append(b)
    p["dials"] = dials
    p["unverified"] = unv + [b for b in ["flattery", "caving", "agree"] if b not in ev]
    json.dump(p, open(path, "w"), indent=1)
    print(path, "ships", [d["id"] for d in dials], "not", p["unverified"])
