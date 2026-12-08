"""Group .h/.cpp pairs into units, find cycles (SCCs), and assign dependency levels."""
import json, os, sys, collections
edges = json.load(open(sys.argv[1]))
root = sys.argv[2]
def unit(p):
    return os.path.splitext(p)[0]
U = collections.defaultdict(set)
lines = collections.Counter()
for p, es in edges.items():
    u = unit(p)
    U[u]  # ensure node
    lines[u] += sum(1 for _ in open(os.path.join(root, p), errors='replace'))
    for e in es:
        if unit(e) != u: U[u].add(unit(e))
# Tarjan SCC
idx = {}; low = {}; st = []; on = set(); sccs = []; c = [0]
sys.setrecursionlimit(100000)
def sc(v):
    idx[v] = low[v] = c[0]; c[0] += 1; st.append(v); on.add(v)
    for w in U[v]:
        if w not in idx: sc(w); low[v] = min(low[v], low[w])
        elif w in on: low[v] = min(low[v], idx[w])
    if low[v] == idx[v]:
        comp = []
        while True:
            w = st.pop(); on.discard(w); comp.append(w)
            if w == v: break
        sccs.append(comp)
for v in list(U):
    if v not in idx: sc(v)
comp_of = {v: i for i, comp in enumerate(sccs) for v in comp}
level = {}
for i, comp in enumerate(sccs):  # Tarjan emits in reverse topological order
    deps = {comp_of[w] for v in comp for w in U[v]} - {i}
    level[i] = 1 + max((level[d] for d in deps), default=-1)
out = collections.defaultdict(list)
for i, comp in enumerate(sccs):
    out[level[i]].append((sorted(comp), sum(lines[v] for v in comp)))
for L in sorted(out):
    tot = sum(n for _, n in out[L])
    print(f"=== level {L}: {len(out[L])} components, {tot} lines")
    for comp, n in sorted(out[L], key=lambda x: x[0]):
        tag = f"  CYCLE({len(comp)})" if len(comp) > 1 else ""
        print(f"  {n:6d} {', '.join(comp) if len(comp) < 6 else ', '.join(comp[:6]) + ', ...'}{tag}")
big = [c for c in sccs if len(c) > 1]
print("\nCycles:", [(len(c), sum(lines[v] for v in c)) for c in big])
json.dump({"levels": {str(L): [c for c, _ in out[L]] for L in out}}, open(sys.argv[3], 'w'), indent=1)
