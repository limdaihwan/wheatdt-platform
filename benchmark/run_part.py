import sys, json, bench as B
mode=sys.argv[1]; seeds=[int(x) for x in sys.argv[2:]]
if mode=="tune":
    df=B.run(seeds)
else:
    import os; tp=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_params.json")))
    df=B.run(seeds, tp["spike"], tp["drift"])
df.to_csv(f"{B.BENCH}/part_{mode}_{'_'.join(map(str,seeds))}.csv", index=False)
