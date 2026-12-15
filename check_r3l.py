import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = 0.05


def main() -> int:
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "r3l" / "r3l.json"
    J = json.load(open(f))
    ok, bad = [], []

    def chk(name, cond):
        (ok if cond else bad).append(name)
        print(f"  [{'pass' if cond else 'FAIL'}] {name}")

    chk("full run, not --quick", not J["quick"])
    with zipfile.ZipFile(HERE / "code_as_run.zip") as z:
        for k, v in J["code_md5"].items():
            chk(f"md5 of {k} in code_as_run.zip matches the run", hashlib.md5(z.read(k)).hexdigest() == v)
    for p in ("B", "A"):
        for arm in ("FedPPO-QR", "FedPPO-Mean"):
            seeds = J["residual"].get(p, {}).get(arm, {})
            chk(f"{p} {arm}: 10 seeds", len(seeds) == 10)
            chk(f"{p} {arm}: fresh agent residual is exactly zero",
                all(r["fresh_max_abs"] == 0.0 for r in seeds.values()))
    r = J["rule"]
    chk("short rule, common cells 4/47520", (r["B"]["common"]["n_viol"], r["B"]["common"]["n_tasks"]) == (4, 47520))
    chk("short rule, further cells 18/433440", (r["B"]["further"]["n_viol"], r["B"]["further"]["n_tasks"]) == (18, 433440))
    chk("NR rule, common cells 27/47520", (r["A"]["common"]["n_viol"], r["A"]["common"]["n_tasks"]) == (27, 47520))
    for p, rows in J["shift_grid"].items():
        chk(f"{p}: 15 shifts on the tuning cells", len(rows) == 15)
        okr = [x for x in rows if x["tune"]["rate"] <= SEL]
        best = min(okr, key=lambda x: (x["tune"]["all_mean"], -abs(x["shift"]))) if okr else None
        if best is not None:
            chk(f"{p}: selected shift follows the rule", J["tuned_shift"][p]["shift"] == best["shift"])
            t = J["tuned_shift"][p]
            chk(f"{p}: selected shift evaluated on 10 + 100 cells",
                len(t["common"]["per_cell"]) == 10 and len(t["further"]["chunk_rates"]) == 10)
    chk("two-level grid has 25 entries", len(J["two_level_grid"]) == 25)
    chk("outer loop grid has 9 entries, each with 10 further blocks",
        len(J["outer_loop"]) == 9 and all(len(o["further"]["chunk_rates"]) == 10 for o in J["outer_loop"].values()))
    st = J["stored_r3h"]
    chk("stored r3h rows found for both timelines", "B" in st and "A" in st)
    print(f"\n{len(ok)} passed, {len(bad)} failed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
