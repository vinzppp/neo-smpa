import gzip, json, glob, numpy as np
succ = {}
for f in glob.glob("/root/mm/results_perceived/pd_direct_v2/confirmation/clean/SwingXtimes*/result.json"):
    r = json.load(open(f)); succ[int(f.split("_ep")[1].split("_")[0])] = r.get("outcome")
tot = {"vis": [], "occ": []}; per_ep = {}
for f in sorted(glob.glob("/root/mm/results_perceived/perception/log/SwingXtimes_ep*_mem3dxd1_m.json.gz")):
    ep = int(f.split("_ep")[1].split("_")[0]); d = json.load(gzip.open(f, "rt"))
    true = {}
    for row in d["rows"]:
        for g in row["gt"]:
            if g[0] == "target": true[g[1]] = np.array(g[3][:2])
    names = sorted(true); T = np.array([true[n] for n in names])
    e = {"vis": [], "occ": [], "ghost": 0, "n": 0, "swap": 0}
    for row in d["rows"]:
        if row["demo"]: continue
        visible = {g[1] for g in row["gt"] if g[0] == "target"}
        for p in row["per"]:
            if p[0] != "target" or not p[3]: continue
            e["n"] += 1
            dist = np.linalg.norm(T - np.array(p[3][:2]), axis=1); k = int(np.argmin(dist))
            if dist[k] > 0.05: e["ghost"] += 1; continue
            (e["vis"] if names[k] in visible else e["occ"]).append(float(dist[k]))
    for k in ("vis", "occ"): tot[k] += e[k]
    q = lambda a: (len(a), round(float(np.median(a))*100, 1) if a else None, round(float(np.percentile(a, 95))*100, 1) if a else None)
    print(ep, succ.get(ep), "targets", len(T), "rows", e["n"], "visible n/med/p95 cm", q(e["vis"]), "occluded", q(e["occ"]), "far>5cm", e["ghost"])
q = lambda a: (len(a), round(float(np.median(a))*100, 2), round(float(np.percentile(a, 95))*100, 2), round(float(np.max(a))*100, 2))
print("ALL visible n/med/p95/max cm", q(tot["vis"]), "occluded", q(tot["occ"]))
