"""Build the #include graph of the HiGHS source tree (read-only analysis)."""
import os, re, sys, json, collections
root = sys.argv[1]
inc = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
files = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        if f.endswith(('.h', '.hpp', '.cpp', '.c')):
            p = os.path.relpath(os.path.join(dp, f), root)
            files[p] = open(os.path.join(dp, f), errors='replace').read()
by_base = collections.defaultdict(list)
for p in files:
    by_base[os.path.basename(p)].append(p)
def resolve(src, name):
    # try relative to the including file, then relative to root, then by basename
    cand = os.path.normpath(os.path.join(os.path.dirname(src), name))
    if cand in files: return cand
    if name in files: return name
    b = by_base.get(os.path.basename(name), [])
    return b[0] if len(b) == 1 else None
edges = {p: sorted({r for n in inc.findall(t) if (r := resolve(p, n)) and r != p}) for p, t in files.items()}
json.dump(edges, open(sys.argv[2], 'w'), indent=1)
def mod(p):
    parts = p.split('/')
    return parts[0] if len(parts) > 1 else '(top)'
dd = collections.defaultdict(collections.Counter)
for p, es in edges.items():
    for e in es:
        if mod(p) != mod(e): dd[mod(p)][mod(e)] += 1
for m in sorted(dd): print(m, '->', dict(dd[m]))
