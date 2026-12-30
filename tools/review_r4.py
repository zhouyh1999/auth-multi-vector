"""Recompute functional references from source arrays, without GEM Python bindings.
Use CPython 3.11+ and numpy. Run with assertions enabled. Only reads existing inputs.
"""
from pathlib import Path
from itertools import combinations
from hashlib import sha256
from collections import Counter, defaultdict
import json, math, struct, sys
import numpy as np

if not __debug__:
    raise SystemExit("run without -O")
D = Path(sys.argv[1]).resolve()
base = D / "synthetic"
source = base / "source"

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines()]

def emit(name, data):
    (D / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")

def raw(name, fmt="<u4"):
    return np.fromfile(source / name, dtype=fmt).tolist()

obs = rows(D/"observations.jsonl")
runlog = rows(base/"requests.jsonl")
spec = load(source/"runner.json")
n, d, width = spec["documents"], spec["dimension"], spec["degree_cap"]
entries = [x if x < n else None for x in raw("entries.u32")]
nc = len(entries)
eps = {u for u in entries if u is not None}
s = raw("adjacency.u32")
adj = [s[i*width:i*width+k] for i,k in enumerate(raw("degree.u32"))]
to = raw("token-offsets.u64","<u8")
mo = raw("membership-offsets.u64","<u8")
ms = raw("memberships.u32")
mem = [set(ms[a:b]) for a,b in zip(mo,mo[1:])]
fc = np.load(source/"codes.npy").tolist()
U = [set(fc[a:b]) for a,b in zip(to,to[1:])]

def closure(seeds, domain):
    seen = set(seeds)
    queue = list(seen)
    for u in queue:
        for v in adj[u]:
            if v in domain and v not in seen:
                seen.add(v)
                queue.append(v)
    return seen

reach = closure(eps, set(range(n)))
ids = sorted(reach)
lid = {u:i for i,u in enumerate(ids)}
P = [{u for u in reach if c in mem[u]} for c in range(nc)]
foreign = [sorted(z-closure([e],z)) if e is not None else sorted(z) for e,z in zip(entries,P)]
df = Counter(k for u in reach for k in U[u])
idf = {k:1+math.log((len(ids)+1)/(v+1)) for k,v in df.items()}
eps_f = max(1e-3,1/max(1,len(idf)))
S = 32767

def quant(x):
    return np.floor(np.asarray(x,np.float32).astype(np.float64)*S).astype(np.int64)

book = quant(np.vstack([np.load(source/"coarse.npy"),np.load(source/"fine.npy")]))
X = quant(np.load(source/"raw.npy"))
snaps = {r["layout"]:r for r in obs if r["kind"]=="snapshot"}
assert set(snaps)=={"ep","uniform","docid","w09"}
models = {(r["layout"],r["c"]):r for r in obs if r["kind"]=="model"}
assert len(models)==len(snaps)*nc
stats = dict(reach=len(reach), excluded=sorted(set(range(n))-reach), eps=sorted(eps),
    locally_unreachable_by_cluster=foreign, slot_count=sum(map(len,P)), unique_codes=len(df))
roots = {}
orders = {}
nil = bytes(32)

def le(*v):
    return struct.pack("<"+"I"*len(v),*v)

def h(data):
    return sha256(data).digest()

def node(k, l, r):
    return h(b"gem.v2.node!"+le(k)+l+r)

def size(v):
    return 1 << (len(v)-1).bit_length() if v else 0

local_nodes,top_nodes,tails={},{},{}
def tree(v,name,c=None):
    def rec(k,lo,w):
        if lo>=len(v): return nil
        tag = b"gem.r4.top!!" if c is None else b"gem.r4.local"
        val = v[lo] if w == 1 else h(tag + le(k) + rec(2*k,lo,w//2) + rec(2*k+1,lo+w//2,w//2))
        if c is None: top_nodes[name,k]=val
        else: local_nodes[name,c,k]=val
        return val
    return rec(1,0,size(v))

# Check field serialization of (9) and (15), taking ordered compressed group elements from Rust.
def domain(tag,payload):
    tag=b"gem.v2.rerank."+tag+b".v1"
    return h(le(len(tag))+tag+payload)

cb_meta=le(nc,len(book)-nc,d)
cb_raw=h(b"gem.v2.cb.raw.v1"+cb_meta+book.astype("<i2").tobytes())
cb_commits=snaps["ep"]["cb_commits"]
cb_ch=h(b"gem.v2.cb.commits.v1"+cb_meta+le(16,len(cb_commits))+b"".join(map(bytes,cb_commits)))
cb_root=h(b"gem.v2.cb.root.v4coarse-then-fine"+cb_meta+le(16)+cb_raw+cb_ch)
entry_digest=h(b"gem.v2.entries.v1"+le(nc)+b"".join(
    b"\x01"+le(lid[x]) if x is not None else b"\x00"+le(2**32-1) for x in entries))
tag = b"gem.v2.quant-spec.v1"
spec_hash = h(le(len(tag)) + tag + b"Q0_FP16\0q_i16\0" + le(d,4) + bytes(32) + le(0)
              + bytes(32) + bytes(32) + bytes(1) + bytes(8))
doc_hashes={}
for o in obs:
    if o["kind"]!="query": continue
    assert bytes(o["cb_raw"])==cb_raw
    assert o["cb_inline"]==(cb_commits if o["cold"] else None)
    assert len(o["docs"])==len(o["openings"])
    for (i,u,l,b),v in zip(o["docs"],o["openings"]):
        assert [i,u,l,b]==[v["new_doc_id"],v["orig_doc_id"],v["token_count"],len(v["block_commitments"])]
        assert not v["meta1_bits"] and not v["meta2_bits"] and bytes(v["low_side_hash"])==nil
        raw_doc=X[to[u]:to[u+1]].astype("<i2").tobytes()
        head=struct.pack("<IH",u,l)
        rh=domain(b"raw",head+le(len(raw_doc))+raw_doc)
        assert bytes(v["raw_payload_hash"])==rh and l==to[u+1]-to[u]
        bh=domain(b"blk",head+le(4,b)+b"".join(map(bytes,v["block_commitments"])))
        side=domain(b"blkside",bh+nil+domain(b"m1",le(0))+domain(b"m2",le(0)))
        tag = b"gem.v2.rerank.dual.v4"
        digest = h(le(len(tag)) + tag + head + le(d,4) + spec_hash + rh + side)
        assert doc_hashes.setdefault(u,digest)==digest
assert set(doc_hashes)==reach
stats.update(document_digests=len(doc_hashes),codebook_root=cb_root.hex(),entry_digest=entry_digest.hex())

# Independent reconstruction of the four graph roots.
for name,z in snaps.items():
    if name in ("ep","uniform"):
        assert z["mode"]["Ppr"]=={"alpha":1/3,"lambda":.5 if name=="ep" else 0.,
                                     "tolerance":1e-13,"max_iterations":4096}
    else: assert z["mode"]=={"w09":"W09","docid":"DocId"}[name]
    assert z["ids"]==ids and z["entries"]==[lid.get(u) for u in entries]
    assert z["nc"]==nc and z["nf"]+nc==len(book) and z["cb_blocks"]==(len(book)+15)//16
    assert z["adj"]==[[lid[v] for v in adj[u]] for u in ids]
    assert z["codes"]==[sorted(U[u]) for u in ids]
    assert z["cb_commits"]==cb_commits and bytes(z["cb_root"])==cb_root
    assert bytes(z["entries_digest"])==entry_digest
    assert z["r"]==[list(doc_hashes[u]) for u in ids]
    assert len(z["post"])==nc
    score = [h(b"gem.v2.score.v1"+le(i,len(U[u]),*sorted(U[u]))) for i,u in enumerate(ids)]
    ah = [h(b"gem.v2.adj.v1"+le(i,len(adj[u]),*[lid[v] for v in adj[u]])) for i,u in enumerate(ids)]
    headers=[]
    orders[name]=[]
    for c,pl in enumerate(z["post"]):
        row = [ids[i] for i in pl]
        orders[name].append(row)
        assert sorted(row)==sorted(P[c])
        assert models[name,c]["order"]==pl
        if name=="docid": assert row==sorted(row)
        ep = entries[c]
        assert (ep in row) if pl else (ep is None)
        ph=h(b"gem.v2.post.v1"+le(c,len(pl),*pl))
        leaves=[]
        for i in pl:
            vs=[lid[v] for v in adj[ids[i]] if v in P[c]]
            group=h(b"gem.r4.group"+le(c,i,len(vs))+b"".join(le(v)+score[v] for v in vs))
            st=node(0x10000001,ah[i],doc_hashes[ids[i]])
            tails[name,c,ids[i]]=node(0x10000002,st,group)
            leaves.append(node(0x10000003,score[i],tails[name,c,ids[i]]))
        headers.append(h(b"gem.r4.cluster" + le(c) + bytes([ep is not None])
                         + le(lid[ep] if ep is not None else 2**32-1) + ph + tree(leaves,name,c)))
    root=tree(headers,name)
    assert root==bytes(z["root"])
    roots[name]=root.hex()

# Freeze deterministic digests separately from signatures, proof randomness and timings.
vectors = dict(codebook_root=cb_root.hex(), entries_digest=entry_digest.hex(),
               ads_roots=roots, docs={str(k):v.hex() for k,v in sorted(doc_hashes.items())})
emit("vectors.json", vectors)
assert vectors == load(Path(__file__).resolve().parents[1] / "docs/evidence/r4/vectors.json")

# Formulae 30-39 by a direct linear solve, subset enumeration and a capacity bound.
errors=defaultdict(float)
cuts=[]
control_cuts = []
reference_cuts = load(Path(__file__).with_name("r4_reference_cuts.json"))
reference_count = 0
details=[]
def close(label,a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape
    diff=float(np.max(np.abs(a-b),initial=0.0))
    errors[label]=max(diff,errors[label])
    assert diff<2e-12,(label,diff)

def check_splits(name,c,ordr,edges,depth=0):
    m=len(ordr)
    if m<=1: return
    a=size(ordr)//2
    subset=set(ordr)
    ee=[(u,v,w) for u,v,w in edges if u in subset and v in subset]
    def cut(L):
        return math.fsum(w for u,v,w in ee if (u in L)!=(v in L))
    actual=cut(set(ordr[:a]))
    if depth==0: close("root_cut",actual,models[name,c]["root_cut"])
    trials = 0
    if m <= 21:
        best = float("inf")
        for side in combinations(sorted(subset), m-a):
            val = cut(set(side))
            trials += 1
            if val < best:
                best, right = val, side
    else:
        # Independent bound. Fix the required number of right slots and minimize
        # the contribution of edges between assigned and unassigned vertices.
        # Edges between two unassigned vertices are omitted and nonnegative.
        best, right = actual, sorted(ordr[a:])
        adj_w = {u: {} for u in subset}
        for u, v, w in ee:
            adj_w[u][v] = adj_w[v][u] = w
        priority = sorted(subset, key=lambda u: (-sum(adj_w[u].values()), u))

        def visit(j, lhs, rhs, fixed):
            nonlocal best, right, trials
            rem = priority[j:]
            k = m-a-len(rhs)
            if k == 0 or k == len(rem):
                chosen = rhs.union(rem) if k else rhs
                trials += 1
                val = cut(chosen)
                if val < best:
                    best, right = val, sorted(chosen)
                return
            left = [sum(w for v,w in adj_w[u].items() if v in rhs) for u in rem]
            other = [sum(w for v,w in adj_w[u].items() if v in lhs) for u in rem]
            delta = sorted(x-y for x,y in zip(other,left))
            if fixed + sum(left) + sum(delta[:k]) > best + 1e-14:
                return
            visit(j+1, lhs | {rem[0]}, rhs, fixed+left[0])
            visit(j+1, lhs, rhs | {rem[0]}, fixed+other[0])

        visit(0, set(), set(), 0.)
    gap = actual-best
    out = cuts if name == "ep" else control_cuts
    out.append(dict(layout=name,cluster=c,depth=depth,n=m,capacity=[a,m-a],trials=trials,
             method="exhaustive" if m <= 21 else "capacity bound",
             block=sorted(ordr),actual_right=sorted(ordr[a:]),optimal_right_example=list(right),
             actual=actual,minimum=best,gap=gap))
    assert abs(gap) < 2e-12, (c,m,gap)
    check_splits(name,c,ordr[:a],ee,depth+1)
    check_splits(name,c,ordr[a:],ee,depth+1)

for name,lam in [("ep",0.5),("uniform",0.0)]:
    for c,group in enumerate(P):
        r=models[name,c]
        us=sorted(group)
        m=len(us)
        assert [ids[i] for i in r["ids"]]==us
        if not us:
            assert not any([r["p"],r["edges"],r["pi"],r["restart"],r["order"]])
            continue
        loc={u:i for i,u in enumerate(us)}
        p=np.zeros((m,m))
        semantic=np.zeros_like(p)
        for i,u in enumerate(us):
            for v in (set(adj[u]) & group)-{u}:
                I=lambda ks:math.fsum(idf[k] for k in ks)
                p[i,loc[v]]=eps_f+I(U[u]&U[v])/I(U[u]|U[v])
            semantic[i] = p[i]
            if p[i].sum(): p[i]/=p[i].sum()
        given=np.zeros_like(p)
        for i,row in enumerate(r["p"]):
            assert len(row)==np.count_nonzero(p[i])
            for j,w in row: given[i,j]=w
        close("transition",given,p)
        restart=np.full(m,(1-lam)/m)
        restart[loc[entries[c]]]+=lam
        close("restart",restart,r["restart"])
        dangling=(p.sum(axis=1)==0)
        pstar=p.copy()
        pstar[dangling]=restart
        pi=np.linalg.solve(np.eye(m)-(2/3)*pstar.T,restart/3)
        close("pi",pi,r["pi"])
        assert min(pi)>0 and r["residual"]<=1e-13
        close("sum_pi",sum(r["pi"]),1.)
        flow=pi[:,None]*p
        weight=flow+flow.T
        es=[(us[i],us[j],float(weight[i,j])) for i,j in zip(*np.nonzero(np.triu(weight,1)))]
        assert len(es)==len(r["edges"])
        close("edges",es,[(us[i],us[j],w) for i,j,w in r["edges"]])
        close("edge_mass",sum(w for _,_,w in r["edges"]),1.-sum(pi[dangling]))
        details.append(dict(layout=name,c=c,n=m,dangling=int(dangling.sum()),ep=entries[c],
             ep_pi=pi[loc[entries[c]]],highest_pi=us[int(pi.argmax())],steps=r["iterations"],
             residual=r["residual"],cut=r["root_cut"]))
        check_splits(name,c,orders[name][c],es)
        if name == "ep":
            sym = semantic + semantic.T
            w09 = [(us[i], us[j], float(sym[i,j])) for i,j in zip(*np.nonzero(np.triu(sym,1)))]
            check_splits("w09", c, orders["w09"][c], w09)
            for cid, block, expected in reference_cuts:
                if cid != c:
                    continue
                assert set(block) <= group and block == sorted(set(block))
                local = [(u,v,w) for u,v,w in es if u in block and v in block]
                size_r = len(block) - size(block)//2
                val = min(math.fsum(w for u,v,w in local if (u in side)!=(v in side))
                          for side in map(set, combinations(block, size_r)))
                close("r3_minimum", val, expected)
                reference_count += 1
assert reference_count == len(reference_cuts) == 165
assert len(cuts) == 170 and len(control_cuts) == 340
stats.update(r3_reference_blocks=reference_count, control_splits=len(control_cuts))
emit("control_cuts.json",control_cuts)
emit("cuts.json",cuts)
for z in details:
    if z["layout"]=="ep":
        u=next(x for x in details if x["layout"]=="uniform" and z["c"]==x["c"])
        assert z["ep_pi"]>u["ep_pi"]
emit("models.json",details)
stats.update(errors=dict(errors),roots=roots,small=sum(x["n"]<=10 for x in cuts),
    large=sum(x["n"]>10 for x in cuts),suboptimal=sum(x["gap"]>2e-12 for x in cuts),
    total_partitions=sum(x["trials"] for x in cuts))

# Original ID simulation. Lists, min/max scans and sort only, no Rust search state machine.
def reference(q):
    par=q["params"]
    t,ef,kr,k=[par[x] for x in ["cluster_top_t","ef_search","rerank_k","k"]]
    m=q["token_count"]
    Q=quant(q["coordinates"]).reshape(m,d)
    T=Q@book.T
    selected=sorted({c for row in T for c in sorted(range(nc),key=lambda j:(-row[j],j))[:t]})
    domain=set.union(*(P[c] for c in selected))
    owners={}
    for c in selected:
        if entries[c] is not None: owners.setdefault(entries[c],c)
    queues=[[c,u] for u,c in owners.items()]
    def dist(u):
        return int(m*S*S-sum(max(row[nc+code] for code in U[u]) for row in T))
    def node_row(item):
        a,u=item
        return dict(doc_id=u,distance=str(a))
    compared=[(dist(u),u) for u in owners]
    visited=set(owners)
    kept=compared[:]
    front=[[x] for x in compared]
    expanded,examined,pruned,stops=[],[],[],[]
    turn=0
    while True:
        old=len(expanded)
        for (c,e),queue in zip(queues,front):
            if not queue: continue
            a,u=min(queue)
            threshold=max(kept)[0]
            if a>threshold:
                stops.append(dict(cluster_id=c,entry_doc_id=e,pass_no=turn,doc_id=u,distance=str(a),lower_bound=str(threshold)))
                stops[-1]["pass"]=stops[-1].pop("pass_no")
                queue.clear()
                continue
            queue.remove((a,u))
            expanded.append(u)
            for v in adj[u]:
                examined.append(v)
                if v not in domain:
                    pruned.append(v)
                    continue
                if v in visited: continue
                visited.add(v)
                b=dist(v)
                compared.append((b,v))
                if len(kept)<ef or b<max(kept)[0]:
                    queue.append((b,v))
                    kept=sorted(kept+[(b,v)])[:ef]
        if old==len(expanded): break
        turn+=1
    kept.sort()
    cand=[u for _,u in kept[:kr]]
    f,e,b,rs=visited,set(expanded),{u for _,u in kept},set(cand)
    assert f==set(owners)|({v for u in e for v in adj[u]}&domain)
    assert rs<=b<=e<=f<=domain<=reach
    trace=dict(selected_clusters=selected,queue_entries=queues,compared=list(map(node_row,compared)),
        expanded=expanded,membership_examined=examined,cluster_pruned=pruned,
        retained=list(map(node_row,kept)),candidates=list(map(node_row,kept[:kr])),early_stops=stops)
    blocks=[]
    ranked=[]
    docs=[]
    for u in cand:
        Y=Q@X[to[u]:to[u+1]].T
        blocks.append(Y)
        length=Y.shape[1]
        docs.append([lid[u],u,length,(length+3)//4])
        ranked.append([u,int(np.max(Y,axis=1).sum())])
    Y=np.hstack(blocks) if blocks else np.zeros((m,0),dtype=np.int64)
    ranked.sort(key=lambda x:(-x[1],x[0]))
    return trace,T,Y,docs,ranked,ranked[:k],f,e,rs

def original(t):
    t=json.loads(json.dumps(t))
    for p in t["queue_entries"]: p[1]=ids[p[1]]
    for key in ("expanded","membership_examined","cluster_pruned"):
        t[key]=[ids[u] for u in t[key]]
    for key in ("compared","retained","candidates","early_stops"):
        for p in t[key]:
            p["doc_id"]=ids[p["doc_id"]]
            if "entry_doc_id" in p: p["entry_doc_id"]=ids[p["entry_doc_id"]]
    return t

# The charged siblings at the top are precisely untouched children of touched internal nodes.
def top_cost(sel):
    parents=set()
    for c in sel:
        j=size(entries)+c
        while j>1:
            j//=2
            parents.add(j)
    return len(parents)+1-len(sel)  # 8 real top-level positions, including empty cluster 7

# Tree recursion over actual wire choices. Also evaluate Eq.24 as a second, distinct count.
def tally(order,sel,f,e,needs):
    ct=Counter()
    depth=Counter()
    own=set()
    scores=set()
    ct["top"]=top_cost(sel)
    for c in sel:
        pl=order[c]
        if not pl: continue
        need=needs[c]
        assert need<=P[c]&f
        unknown=P[c]-e
        ct["hidden_roots"]+=int(bool(unknown))
        ct["eq23"]+=1-len(need&e)
        def visit(a,w,lvl):
            real=set(pl[a:a+w])
            if not real: return
            if not real&unknown:
                own.update(real)
                scores.update(real)
                for u in real: scores.update(set(adj[u])&P[c])
            elif not real&need:
                ct["idle_roots" if not lvl else "siblings"]+=1
            elif w==1:
                scores.update(real)
                ct["self_tails"]+=1
            else:
                visit(a,w//2,lvl+1)
                visit(a+w//2,w//2,lvl+1)
        visit(0,size(pl),0)
        # Boundaries and ancestors derived from slot numbers, independently of visit().
        active=set()
        hidden=set()
        nonpad=set()
        for i,u in enumerate(pl):
            j=size(pl)+i
            while j:
                if j<size(pl) and u in need: active.add(j)
                if u in unknown: hidden.add(j)
                nonpad.add(j)
                j//=2
        ct["eq23"]+=len(active)
        ct["padding"]+=sum((2*j+1) not in nonpad for j in active)
        for j in active:
            if 2*j in hidden and 2*j+1 in hidden:
                depth[j.bit_length()-1]+=1
    ct["eq23"]+=ct["top"]
    assert own==e and scores==f,(own^e,scores^f)
    H=ct["top"]+ct["idle_roots"]+ct["siblings"]+ct["self_tails"]
    assert H==ct["top"]+ct["hidden_roots"]+sum(depth.values())
    return H,ct,[depth[i] for i in range(max(depth,default=-1)+1)]


# Independently serialize the mandatory payload and all digest bytes. Choice bits come from
# the actual proof. They are decoded separately above and validated by coverage and cost.
def varint(u):
    assert u>=0
    return bytes([u]) if u<128 else bytes([128+(u%128)])+varint(u//128)

def delta(items, value):
    out=bytearray(varint(len(items)))
    prev=-1
    for i in sorted(items):
        out+=varint(i-prev-1)+value(i)
        prev=i
    return out

def graph_bytes(name,sel,f,e,rs,need,bits):
    width=(len(ids)-1).bit_length()
    out=bytearray()
    for c in sel:
        pl=orders[name][c]
        out+=varint(len(pl))
        packed=sum(lid[u]<<(j*width) for j,u in enumerate(pl))
        out+=packed.to_bytes((len(pl)*width+7)//8,"little")
    def zig(v): return varint(2*v if v>=0 else -2*v-1)
    def links(i):
        row=adj[ids[i]]
        return varint(len(row))+b"".join(zig(lid[v]-i) for v in row)
    out+=delta([lid[u] for u in f],lambda i:delta(U[ids[i]],lambda k:b""))
    out+=delta([lid[u] for u in e],links)
    out+=delta([lid[u] for u in e-rs],lambda i:doc_hashes[ids[i]])
    out+=bytes(bits)
    for c in sel:
        pl=orders[name][c]
        def emit_part(k,a,w):
            real=set(pl[a:a+w])
            if real<=e: return
            if not real&need[c]:
                out.extend(local_nodes[name,c,k])
            elif w==1:
                out.extend(tails[name,c,pl[a]])
            else:
                emit_part(2*k,a,w//2)
                emit_part(2*k+1,a+w//2,w//2)
        emit_part(1,0,size(pl))
    active={size(entries)+c for c in sel}
    while active!={1}:
        for j in sorted(active):
            if j^1 not in active: out+=top_nodes[name,j^1]
        active={j//2 for j in active}
    return bytes(out)

def check_ads(z,sel,f,e,rs):
    name=z["layout"]
    src=snaps[name]
    assert z["s"]==sorted(lid[u] for u in f) and z["w"]==sorted(lid[u] for u in e)
    assert z["codes"]=={str(lid[u]):sorted(U[u]) for u in f}
    assert z["adj"]=={str(lid[u]):[lid[v] for v in adj[u]] for u in e}
    assert z["digests"]=={str(lid[u]):src["r"][lid[u]] for u in e-rs}
    assert z["post"]==[src["post"][c] for c in sel]
    order=orders[name]
    cnt=Counter(u for c in sel for u in P[c])
    meta=z["meta"]
    needs=defaultdict(set)
    j=0
    for c in sel:
        for u in order[c]:
            if u not in f: continue
            if u in e and cnt[u]==1:
                needs[c].add(u)
            else:
                if (meta[j//8]>>(j%8))&1: needs[c].add(u)
                j+=1
    assert len(meta)==(j+7)//8 and (j%8==0 or meta[-1]>>(j%8)==0)
    assert graph_bytes(name,sel,f,e,rs,needs,meta).hex()==z["graph_hex"]
    b=z["bill"]
    p=b["proj"]
    assert len(meta)==b["meta_bytes"]
    H,ct,depth=tally(order,sel,f,e,needs)
    assert H==b["hash_count"] and 32*H==b["ads_hash_bytes"]
    assert sum(b[k+"_bytes"] for k in ["postings","codes","adj","rerank_digest","meta","ads_hash"])==b["total_bytes"]
    for key in ("top","hidden_roots","siblings","idle_roots","self_tails","neighbor_groups"):
        assert ct[key]==p[key],(key,ct,p)
    assert depth==p["fork_by_depth"]
    raw = defaultdict(set)
    for c,i in p["raw_cover"]:
        assert c in sel and ids[i] not in raw[c]
        raw[c].add(ids[i])
    raw_h, raw_ct, _ = tally(order, sel, f, e, raw)
    assert raw_h == H and raw_ct["eq23"] == p["unfolded_h"]
    assert p["padding_credit"] == raw_ct["padding"]
    assert p["known_credit"] == raw_ct["eq23"] - raw_ct["padding"] - H
    assert p["fold_credit"] == p["padding_credit"] + p["known_credit"]
    assert p["unfolded_h"]-p["fold_credit"]==H
    fixed=defaultdict(set)
    for u in f:
        offers=[]
        for c in sel:
            if u not in P[c]: continue
            if u in e:
                offers.append((0,c,u))
            else:
                offers.append((1,c,u))
                offers.extend((0,c,v) for v in e&P[c] if u in adj[v])
        _,c,v=min(offers)
        fixed[c].add(v)
    assert sorted([c,lid[v]] for c in fixed for v in fixed[c])==p["fixed_cover"]
    fixed_h,_,_=tally(order,sel,f,e,fixed)
    assert fixed_h==p["fixed_cover_h"]
    return dict(h=H,fixed=fixed_h,top=ct["top"],tails=ct["self_tails"],idle=ct["idle_roots"],
        siblings=ct["siblings"],literal23_wire=ct["eq23"],padding_wire=ct["padding"],
        unfolded_raw=p["unfolded_h"],padding_raw=p["padding_credit"],known=p["known_credit"],bits=j,graph_bytes=b["total_bytes"],
        open_wire={c:sorted(v) for c,v in needs.items() if v})

queries=load(base/"queries.json")
for i,t,ef,kr,k in [(0,8,1,1,1),(1,8,2,2,1),(2,8,64,64,64),(3,1,4,2,2),(4,1,64,64,64),(5,7,7,7,3)]:
    queries.append(dict(queries[i],query_id=900+i,params=dict(k=k,rerank_k=kr,ef_search=ef,cluster_top_t=t)))
got={(r["q"]["query_id"],r["layout"],r["cold"]):r for r in obs if r["kind"]=="query"}
archive={(r["query_id"],r["layout"],r["visit"]=="cold"):r for r in runlog}
assert len(archive)==len(runlog)==24*8
assert all(row["protocol_version"] == 4 and row["build"]["cut_policy"] == "Exact" for row in runlog)
assert len(got)==len(obs)-len(snaps)-len(models)==30*8
checks=[]
counts=Counter()
for q in queries:
    qid=q["query_id"]
    tr,T,Y,docs,ranked,claim,f,e,rs=reference(q)
    sel=tr["selected_clusters"]
    counts.update(dict(queries=1,compared=len(f),expanded=len(e),reranked=len(rs),examined=len(tr["membership_examined"]),
            pruned=len(tr["cluster_pruned"]),stops=len(tr["early_stops"]),table_cells=T.size,doc_cells=Y.size,
            over_ef=int(len(tr["queue_entries"])>q["params"]["ef_search"]),
            short_k=int(len(claim)<q["params"]["k"]),empty_selected=int(7 in sel),
            shared_ep=int(0 in sel and 1 in sel)))
    for name in sorted(snaps):
        for cold in (True,False):
            z=got[qid,name,cold]
            assert z["q"]["dimension"]==q["dimension"]==d
            assert z["q"]["params"]==q["params"] and z["q"]["token_count"]==q["token_count"]
            assert np.array_equal(quant(z["q"]["coordinates"]),quant(q["coordinates"]))
            assert original(z["trace"])==tr,(qid,name,"trace")
            assert z["t"]==T.reshape(-1).tolist(),(qid,name,"T")
            assert z["y"]==Y.reshape(-1).tolist(),(qid,name,"Y")
            assert z["docs"]==docs and z["claim"]==claim
            assert z["cb_proof"]>0 and bool(z["doc_proof"])==bool(docs)
            back=lambda rows:[[lid[u],u,v*((1/S)*(1/S))] for u,v in rows]
            assert z["rank"]==back(ranked) and z["top"]==back(claim)
            x=check_ads(z,sel,f,e,rs)
            assert z["cb_wire"] == z["cb_total"] >= z["cb_subtotal"]
            assert z["doc_wire"] == z["doc_total"] >= z["doc_subtotal"]
            if qid<900:
                old=archive[qid,name,cold]
                res=old["result"]
                assert old["ok"] and res["trace_orig"]==tr and res["ranked_integer_orig"]==ranked
                assert res["graph"]["hash_count"]==x["h"]
                assert res["vo_bytes"]==sum(res["wire_bytes"].values())==z["bytes"]
                assert res["wire_bytes"]["joint_block"]==z["cb_wire"]
                assert res["wire_bytes"]["document_block"]==z["doc_wire"]
            if cold:
                record=dict(qid=qid,layout=name,sel=sel,F=len(f),E=len(e),B=len(tr["retained"]),
                   candidates=[r[1] for r in docs],answer=claim,stops=len(tr["early_stops"]),
                   cold_bytes=z["bytes"],**x)
            else:
                assert all(record[k]==v for k,v in x.items())
                record["warm_bytes"]=z["bytes"]
                checks.append(record)
        if qid in (100,900,902,904) and name=="ep":
            emit("query_"+str(qid)+".json",dict(row=record,trace=tr,docs=docs))
stats["queries"]=dict(counts)
stats.update(graph_bytes_checked=sum(len(x["graph_hex"])//2 for x in got.values()),
             cb_wire_errors=sum(x["cb_wire"]!=x["cb_total"] for x in got.values()),
             doc_wire_errors=sum(x["doc_wire"]!=x["doc_total"] for x in got.values()),
             cb_subtotal_differences=sum(x["cb_wire"]!=x["cb_subtotal"] for x in got.values()),
             doc_subtotal_differences=sum(x["doc_wire"]!=x["doc_subtotal"] for x in got.values()))
stats.update(fresh_verified=len(got),archive_rows_checked=len(archive),
    h_cases=len(checks),h_min=min(x["h"] for x in checks),h_max=max(x["h"] for x in checks),
    known_discount_cases=sum(x["known"] > 0 for x in checks),
    wire_vs_raw_23=sum(x["literal23_wire"]!=x["unfolded_raw"] for x in checks))
example = next(x for x in checks if x["qid"]==904 and x["layout"]=="docid")
assert [example[k] for k in ("unfolded_raw","padding_raw","known","h")] == [8,3,0,5]
emit("docid_904.json", example)
bill=got[100,"ep",True]
assert {k:bill[k] for k in ["cb_wire","doc_wire","cb_subtotal","doc_subtotal","bytes"]}==dict(
    cb_wire=964,doc_wire=1555,cb_subtotal=923,doc_subtotal=1266,bytes=3936)
ar=archive[100,"ep",True]["result"]
assert ar["wire_bytes"]["joint_block"]==bill["cb_wire"] and ar["wire_bytes"]["document_block"]==bill["doc_wire"]
emit("bill_100.json",dict(query_id=100,layout="ep",visit="cold",docs=bill["docs"],graph=bill["bill"],
    from_cli=ar["wire_bytes"],verified_again={k:bill[k] for k in ["cb_wire","doc_wire","cb_subtotal","doc_subtotal","bytes"]}))
emit("queries.json",checks)
emit("summary.json",stats)
print(json.dumps(stats,ensure_ascii=False,indent=2))
