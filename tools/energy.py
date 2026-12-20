"""
energy.py -- reads the Vivado power reports of every design and makes the
power / latency / energy table (energy per image = core power x busy time).

Use (after reports.tcl was run for each project):
    python energy.py
It looks in ../reports/<project>/power_saif.rpt and uses the busy times
measured in simulation (results.json from train_784.py = test-set average).
Edit the LATENCY table below if you use other settings.
"""
import os, re, json, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = json.load(open(os.path.join(ROOT, "out784", "results.json")))
cyc = RES["cycles"]

# project name -> (label, average busy time in us over the test set)
LATENCY = {
    "p_snn_base":                                  ("SNN, no ideas (baseline)", cyc["base"] / 100),
    "p_snn_fast_earlyexit0_memenable0_eventdriven0": ("SNN, idea 1 (parallel)", cyc["P"] / 100),
    "p_snn_fast_earlyexit0_memenable0":            ("SNN, ideas 1+2 (+event-driven)", cyc["P+E"] / 100),
    "p_snn_fast_earlyexit0":                        ("SNN, ideas 1+2+3 (+memory enable)", cyc["P+E+M"] / 100),
    "p_snn_fast":                                  ("SNN, all 4 ideas (+early exit)", cyc["P+E+M+EE"] / 100),
    "p_ann":                                       ("ANN, 32 DSP lanes", RES["ann_cycles"] / 100),
}

def grab(txt, pat, default=None):
    m = re.search(pat, txt); return m.group(1) if m else default

def parse(path):
    t = open(path, errors="ignore").read()
    return dict(
        total=float(grab(t, r"\| Total On-Chip Power \(W\)\s*\|\s*([\d.]+)")),
        dyn=float(grab(t, r"\| Dynamic \(W\)\s*\|\s*([\d.]+)")),
        static=float(grab(t, r"\| Device Static \(W\)\s*\|\s*([\d.]+)")),
        conf=grab(t, r"\| Confidence Level\s*\|\s*(\w+)"),
        nets=grab(t, r"\| Design Nets Matched\s*\|\s*([^|]+?)\s*\|", "n/a"),
        core=float(grab(t, r"\|\s+u_core\s+\|\s*([\d.]+)")),
    )

rows = []
for proj, (label, lat_us) in LATENCY.items():
    p = os.path.join(ROOT, "reports", proj, "power_saif.rpt")
    if not os.path.exists(p):
        print(f"(skip {proj}: {p} not found)"); continue
    r = parse(p)
    e_uJ = r["core"] * lat_us                       # W x us = uJ
    rows.append((label, lat_us, r, e_uJ))

print(f"\n{'Design':38s} {'latency':>12s} {'core P':>8s} {'dyn P':>7s} {'total':>7s} {'energy/img':>12s}  conf / nets")
for label, lat, r, e in rows:
    lat_s = f"{lat/1000:.2f} ms" if lat > 1000 else f"{lat:.2f} us"
    e_s = f"{e:.3f} uJ" if e < 1000 else f"{e/1000:.2f} mJ"
    print(f"{label:38s} {lat_s:>12s} {r['core']*1000:6.0f}mW {r['dyn']*1000:5.0f}mW {r['total']*1000:5.0f}mW {e_s:>12s}  {r['conf']} / {r['nets']}")
if rows:
    with open(os.path.join(ROOT, "reports", "energy_table.csv"), "w") as f:
        f.write("design,latency_us,core_W,dynamic_W,total_W,static_W,energy_uJ,confidence,nets_matched\n")
        for label, lat, r, e in rows:
            f.write(f"{label},{lat:.3f},{r['core']},{r['dyn']},{r['total']},{r['static']},{e:.5f},{r['conf']},{r['nets']}\n")
    print("\nwritten reports/energy_table.csv")
