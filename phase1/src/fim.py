"""Phase 2 — Frequent itemset mining, written from scratch.

All miners take a boolean transaction matrix X (n x m) and an absolute min count,
and return {frozenset(item_ids): support_count}.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import comb

import numpy as np


def min_count(n: int, minsup: float) -> int:
    return int(np.ceil(minsup * n))


# ======================================================================= Apriori (L6)
def apriori_gen(prev: list[tuple], prev_set: set) -> list[tuple]:
    """Join step (share k-2 prefix) + prune step (every (k-1)-subset must be frequent)."""
    prev = sorted(prev)
    out = []
    for i in range(len(prev)):
        a = prev[i]
        for j in range(i + 1, len(prev)):
            b = prev[j]
            if a[:-1] != b[:-1]:
                break                      # sorted, so no later b shares the prefix
            cand = a + (b[-1],)
            if all(s in prev_set for s in combinations(cand, len(cand) - 1)):
                out.append(cand)
    return out


def horizontal(X: np.ndarray) -> list[list[int]]:
    """Horizontal layout: one sorted item list per transaction (plain Python ints)."""
    return [np.flatnonzero(r).tolist() for r in X]


def mask(items) -> int:
    m = 0
    for i in items:
        m |= 1 << i
    return m


def subset_count(txns: list[list[int]], cands: list[tuple], k: int) -> dict:
    """One horizontal DB pass (pure Python). Per transaction, use whichever is cheaper:
    enumerate its k-subsets and look them up (hash-tree style), or test each candidate's
    bitmask against the transaction bitmask."""
    counts = dict.fromkeys(cands, 0)
    if not cands:
        return counts
    active = set().union(*cands)                   # transaction trimming
    cmasks = [(c, mask(c)) for c in cands]
    nc = len(cands)
    for t in txns:
        t = [i for i in t if i in active]
        m = len(t)
        if m < k:
            continue
        if comb(m, k) <= nc:
            for s in combinations(t, k):
                if s in counts:
                    counts[s] += 1
        else:
            tm = mask(t)
            for c, cm in cmasks:
                if tm & cm == cm:
                    counts[c] += 1
    return counts


def frequent_1(txns: list[list[int]], mc: int) -> dict:
    c = defaultdict(int)
    for t in txns:
        for i in t:
            c[i] += 1
    return {(i,): n for i, n in c.items() if n >= mc}


def apriori(X: np.ndarray, mc: int, max_len: int | None = None, stats: dict | None = None) -> dict:
    txns = horizontal(X)
    level = frequent_1(txns, mc)
    result = {frozenset(k): v for k, v in level.items()}
    k = 1
    while level and (max_len is None or k < max_len):
        cands = apriori_gen(list(level), set(level))
        if stats is not None:
            stats.setdefault("candidates", []).append(len(cands))
        counts = subset_count(txns, cands, k + 1)
        level = {c: n for c, n in counts.items() if n >= mc}
        result.update({frozenset(c): v for c, v in level.items()})
        k += 1
    return result


# =================================================================== DHP (L9, Park et al.)
def dhp(X: np.ndarray, mc: int, buckets: int = 1024, max_len: int | None = None,
        stats: dict | None = None) -> dict:
    """Apriori + Direct Hashing: during pass 1, hash every 2-subset of each transaction
    into `buckets` counters; a pair becomes a C2 candidate only if its bucket count >= mc
    (a bucket's count upper-bounds every pair in it). Later passes use Apriori with
    transaction trimming. buckets < #pairs (4950 here) so collisions are real."""
    txns = horizontal(X)
    item_c = defaultdict(int)
    table = [0] * buckets
    for t in txns:
        for i in t:
            item_c[i] += 1
        for a, b in combinations(t, 2):
            table[(a * 131 + b) % buckets] += 1
    level = {(i,): n for i, n in item_c.items() if n >= mc}
    result = {frozenset(k): v for k, v in level.items()}
    if max_len == 1 or not level:
        return result
    f1 = sorted(i for (i,) in level)
    c2_apriori = list(combinations(f1, 2))
    cands = [p for p in c2_apriori if table[(p[0] * 131 + p[1]) % buckets] >= mc]
    if stats is not None:
        stats["C2_apriori"], stats["C2_dhp"] = len(c2_apriori), len(cands)
        stats.setdefault("candidates", []).append(len(cands))
    k = 2
    while cands:
        counts = subset_count(txns, cands, k)
        level = {c: n for c, n in counts.items() if n >= mc}
        result.update({frozenset(c): v for c, v in level.items()})
        if not level or (max_len and k >= max_len):
            break
        keep = set().union(*level)                 # DHP trimming: drop dead items
        txns = [[i for i in t if i in keep] for t in txns]
        txns = [t for t in txns if len(t) > k]
        cands = apriori_gen(list(level), set(level))
        if stats is not None:
            stats["candidates"].append(len(cands))
        k += 1
    return result


# ================================================================= DIC (L8, Brin et al.)
def dic(X: np.ndarray, mc: int, M: int = 10_000, max_len: int | None = None,
        stats: dict | None = None) -> dict:
    """Dynamic Itemset Counting. States: DC dashed circle (counting, below mc so far),
    DS dashed square (counting, already >= mc), SC/SS solid circle/square (counted over
    one full cycle of the DB: infrequent/frequent). At each checkpoint (every M txns),
    DC->DS promotions spawn supersets whose immediate subsets are all squares; new
    itemsets start counting immediately instead of waiting for the next full pass."""
    txns = horizontal(X)
    tmasks = [mask(t) for t in txns]
    n = len(txns)
    bounds = list(range(0, n, M)) + [n]
    nblocks = len(bounds) - 1
    count, seen, st = {}, {}, {}            # itemset(tuple) -> count / txns seen / state
    for i in range(X.shape[1]):
        count[(i,)], seen[(i,)], st[(i,)] = 0, 0, "DC"
    squares = set()                         # DS ∪ SS
    universe = sorted(range(X.shape[1]))
    dashed = list(count)
    b, passes_blocks = 0, 0
    while dashed:
        lo, hi = bounds[b], bounds[b + 1]
        dm = [(s, mask(s)) for s in dashed]
        for tm in tmasks[lo:hi]:
            for s, sm in dm:
                if tm & sm == sm:
                    count[s] += 1
        size = hi - lo
        promoted = []
        for s in dashed:
            seen[s] += size
            if st[s] == "DC" and count[s] >= mc:
                st[s] = "DS"
                squares.add(s)
                promoted.append(s)
            if seen[s] >= n:                # full cycle -> solid
                st[s] = "SS" if count[s] >= mc else "SC"
        for s in promoted:                  # spawn supersets
            if max_len and len(s) >= max_len:
                continue
            for i in universe:
                if i in s:
                    continue
                c = tuple(sorted(s + (i,)))
                if c in st:
                    continue
                if all(sub in squares for sub in combinations(c, len(c) - 1)):
                    count[c], seen[c], st[c] = 0, 0, "DC"
        dashed = [s for s, v in st.items() if v in ("DC", "DS")]
        b = (b + 1) % nblocks
        passes_blocks += 1
    if stats is not None:
        stats["passes"] = passes_blocks / nblocks
        stats["tracked"] = len(st)
    return {frozenset(s): count[s] for s, v in st.items() if v == "SS"}


# ===================================================================== FP-Growth (L7)
class _Node:
    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item, parent):
        self.item, self.count, self.parent = item, 0, parent
        self.children, self.link = {}, None


def _build_tree(weighted_txns, mc):
    freq = defaultdict(int)
    for t, w in weighted_txns:
        for i in t:
            freq[i] += w
    freq = {i: c for i, c in freq.items() if c >= mc}
    if not freq:
        return None, None, freq
    order = sorted(freq, key=lambda i: (-freq[i], i))
    rank = {i: r for r, i in enumerate(order)}
    root = _Node(None, None)
    header = {i: None for i in order}     # item -> first node in node-link chain
    tail = {}
    for t, w in weighted_txns:
        path = sorted((i for i in t if i in rank), key=rank.__getitem__)
        node = root
        for i in path:
            child = node.children.get(i)
            if child is None:
                child = _Node(i, node)
                node.children[i] = child
                if header[i] is None:
                    header[i] = child
                else:
                    tail[i].link = child
                tail[i] = child
            child.count += w
            node = child
    return root, header, freq


def _single_path(root):
    path, node = [], root
    while node.children:
        if len(node.children) > 1:
            return None
        node = next(iter(node.children.values()))
        path.append((node.item, node.count))
    return path


def _mine(weighted_txns, mc, suffix, out, max_len):
    root, header, freq = _build_tree(weighted_txns, mc)
    if root is None:
        return
    path = _single_path(root)
    if path is not None:                   # single-path shortcut: emit all combinations
        for r in range(1, len(path) + 1):
            if max_len and len(suffix) + r > max_len:
                break
            for combo in combinations(path, r):
                out[frozenset(suffix + [i for i, _ in combo])] = min(c for _, c in combo)
        return
    for item in reversed(list(header)):    # least frequent first
        new_suffix = suffix + [item]
        out[frozenset(new_suffix)] = freq[item]
        if max_len and len(new_suffix) >= max_len:
            continue
        cond, node = [], header[item]      # conditional pattern base
        while node is not None:
            prefix, p = [], node.parent
            while p.item is not None:
                prefix.append(p.item)
                p = p.parent
            if prefix:
                cond.append((prefix, node.count))
            node = node.link
        if cond:
            _mine(cond, mc, new_suffix, out, max_len)


def fpgrowth(X: np.ndarray, mc: int, max_len: int | None = None) -> dict:
    txns = [(np.flatnonzero(r).tolist(), 1) for r in X]
    out = {}
    _mine(txns, mc, [], out, max_len)
    return out


# ======================================================== Vertical layout (beyond class)
def vertical(X: np.ndarray) -> list[int]:
    """Tidset of each item as a Python int bitset (bit t set <=> transaction t has item)."""
    return [int.from_bytes(np.packbits(X[:, j], bitorder="little").tobytes(), "little")
            for j in range(X.shape[1])]


# ================================================================ ECLAT (Zaki 2000)
def eclat(X: np.ndarray, mc: int, max_len: int | None = None, tidset: str = "bitset") -> dict:
    """Depth-first over prefix equivalence classes; support(PXY) = |t(PX) & t(PY)|.
    tidset="bitset": Python-int bit vectors; tidset="set": Python sets of tids (textbook)."""
    if tidset == "set":
        tids = [set(np.flatnonzero(X[:, j]).tolist()) for j in range(X.shape[1])]
        size = len
    else:
        tids = vertical(X)
        size = int.bit_count
    out = {}

    def rec(nodes, depth):
        for i, (xi, ti) in enumerate(nodes):
            out[xi] = size(ti)
            if max_len and depth >= max_len:
                continue
            child = []
            for xj, tj in nodes[i + 1:]:
                t = ti & tj
                if size(t) >= mc:
                    child.append((xi | xj, t))
            if child:
                rec(child, depth + 1)

    top = [(frozenset([j]), t) for j, t in enumerate(tids) if size(t) >= mc]
    rec(top, 1)
    return out


# ============================================================ CHARM (Zaki & Hsiao 2002)
class _TidSum:
    """sum of tids of a bitset via bit planes: sum = sum_b 2^b * |T & plane_b|."""
    def __init__(self, n):
        t = np.arange(n)
        self.planes = [int.from_bytes(np.packbits(((t >> b) & 1).astype(bool), bitorder="little").tobytes(), "little")
                       for b in range(max(1, (n - 1).bit_length()))]

    def __call__(self, T):
        return sum((T & p).bit_count() << b for b, p in enumerate(self.planes))


def charm(X: np.ndarray, mc: int, stats: dict | None = None) -> dict:
    """Closed frequent itemsets with diffsets (dCHARM).
    Node = [itemset, diffset d(PX) = t(P) - t(PX), support, tidsum].
    Root prefix P = {} with t(P) = all transactions, so d(X) = ALL - t(X).
    Child of Xi, Xj:  d(PXiXj) = d(PXj) - d(PXi),  sup = sup(PXi) - |d|.
    Four CHARM properties on tidsets, tested via diffsets (t(Xi) ⊆ t(Xj) <=> d(Xi) ⊇ d(Xj)):
      1 t(Xi) = t(Xj): Xi <- Xi∪Xj, drop Xj     2 t(Xi) ⊂ t(Xj): Xi <- Xi∪Xj
      3 t(Xi) ⊃ t(Xj): drop Xj, add child       4 otherwise:     add child
    Subsumption check hashes closed sets by (support, tidsum); tidsum(PXY) = tidsum(PX) - sum(d)."""
    n = X.shape[0]
    tids = vertical(X)
    ALL = (1 << n) - 1
    tsum = _TidSum(n)
    total = n * (n - 1) // 2
    closed = defaultdict(list)          # (sup, tidsum) -> [frozenset]
    max_diff = [0]

    def subsumed(items, key):
        return any(items <= c for c in closed[key])

    def rec(nodes):
        nodes.sort(key=lambda nd: nd[2])        # increasing support
        removed = [False] * len(nodes)
        for i in range(len(nodes)):
            if removed[i]:
                continue
            xi, di, si, hi = nodes[i]
            new = []
            for j in range(i + 1, len(nodes)):
                if removed[j]:
                    continue
                xj, dj = nodes[j][0], nodes[j][1]
                d = dj & ~di
                s = si - d.bit_count()
                if s < mc:
                    continue
                max_diff[0] = max(max_diff[0], d.bit_count())
                sup_i_in_j = (dj & ~di) == 0    # d(Xj) ⊆ d(Xi) <=> t(Xi) ⊆ t(Xj)
                sup_j_in_i = (di & ~dj) == 0    # t(Xj) ⊆ t(Xi)
                if sup_i_in_j and sup_j_in_i:            # property 1
                    removed[j] = True
                    xi = xi | xj
                    for nd in new:
                        nd[0] = nd[0] | xj
                elif sup_i_in_j:                          # property 2
                    xi = xi | xj
                    for nd in new:
                        nd[0] = nd[0] | xj
                elif sup_j_in_i:                          # property 3
                    removed[j] = True
                    new.append([xi | xj, d, s, hi - tsum(d)])
                else:                                     # property 4
                    new.append([xi | xj, d, s, hi - tsum(d)])
            for nd in new:                                # prefix may have grown
                nd[0] = nd[0] | xi
            if new:
                rec(new)
            key = (si, hi)
            if not subsumed(xi, key):
                closed[key].append(xi)

    top = []
    for j, t in enumerate(tids):
        s = t.bit_count()
        if s >= mc:
            top.append([frozenset([j]), ALL & ~t, s, tsum(t)])
    rec(top)
    out = {c: s for (s, _), lst in closed.items() for c in lst}
    if stats is not None:
        stats["max_diffset_len"] = max_diff[0]
    return out


def maximal_from_closed(cfi: dict) -> dict:
    """Every MFI is closed. Scan CFI longest-first; C is maximal iff it is not a subset of
    an already-found maximal set (any frequent proper superset lies under a longer MFI).
    Subset tests use item bitmasks, checked only against MFIs containing C's rarest item."""
    by_item = defaultdict(list)                 # item -> bitmasks of MFIs containing it
    mfi = []
    for c in sorted(cfi, key=len, reverse=True):
        cm = mask(c)
        probe = min(c, key=lambda i: len(by_item[i]))
        if not any(cm & m == cm for m in by_item[probe]):
            mfi.append(c)
            for i in c:
                by_item[i].append(cm)
    return {m: cfi[m] for m in mfi}


# ------------------------------------------------- reference post-processing (validation)
def closed_from_fi(fi: dict) -> dict:
    items = {i for s in fi for i in s}
    return {s: c for s, c in fi.items()
            if not any(fi.get(s | {i}) == c for i in items - s)}


def maximal_from_fi(fi: dict) -> dict:
    items = {i for s in fi for i in s}
    return {s: c for s, c in fi.items() if not any((s | {i}) in fi for i in items - s)}


# ========================================================= A-Close (Pasquier et al. 1999)
def aclose(X: np.ndarray, mc: int, stats: dict | None = None) -> dict:
    """Closed frequent itemsets via generators.
    Pass k: Apriori-style candidate k-generators (join + prune: every (k-1)-subset must be
    a generator), counted in one horizontal DB pass. A candidate g is NOT a generator if
    sup(g) == sup(s) for some (k-1)-subset s (then g ⊆ closure(s)); it is pruned.
    Closure phase: closure(g) = ∩ of transactions containing g, computed for every generator
    (vertical bitsets: item i ∈ closure(g) <=> t(g) ⊆ t(i)). CFI = set of closures."""
    txns = horizontal(X)
    level = frequent_1(txns, mc)
    gens = dict(level)                              # generator tuple -> support
    pruned_total = 0
    k = 1
    while level:
        cands = apriori_gen(list(level), set(level))
        counts = subset_count(txns, cands, k + 1)
        nxt = {}
        for c, n in counts.items():
            if n < mc:
                continue
            if any(gens.get(s) == n for s in combinations(c, k)):
                pruned_total += 1                   # same support as a subset: not a generator
                continue
            nxt[c] = n
        gens.update(nxt)
        level = nxt
        k += 1
    tids = vertical(X)
    closed = {}
    for g, n in gens.items():
        t = -1
        for i in g:
            t &= tids[i]
        clo = frozenset(i for i, ti in enumerate(tids) if t & ~ti == 0)
        closed[clo] = n
    if stats is not None:
        stats["generators"], stats["pruned_non_generators"] = len(gens), pruned_total
    return closed


# ========================================================= Max-Miner (Bayardo 1998)
def maxminer(X: np.ndarray, mc: int, stats: dict | None = None) -> dict:
    """Maximal frequent itemsets over the set-enumeration tree of candidate groups
    g = (head h(g), tail t(g)). Bayardo's three ideas:
      * item ordering: tail items sorted by increasing support (most-pruning first),
      * look-ahead: if h ∪ t is frequent, report it and skip the whole subtree,
      * superset pruning: skip g if h ∪ t is contained in an already-found maximal set.
    Supports are counted with vertical bitsets (depth-first variant, as in GenMax/MAFIA);
    a final subsumption filter removes non-maximal candidates."""
    tids = vertical(X)
    found, masks = [], []
    lookahead_hits = [0]

    def covered(m):
        return any(m & f == m for f in masks)

    def rec(head, htid, tail):
        ext = []
        for i in tail:
            t = htid & tids[i]
            c = t.bit_count()
            if c >= mc:
                ext.append((c, i, t))
        if not ext:
            m = mask(head)
            if head and not covered(m):
                found.append((frozenset(head), htid.bit_count())); masks.append(m)
            return
        ext.sort()
        items = [i for _, i, _ in ext]
        full = head + items
        fm = mask(full)
        if covered(fm):                                   # superset pruning
            return
        t_all = htid
        for _, _, t in ext:
            t_all &= t
        if t_all.bit_count() >= mc:                       # look-ahead
            lookahead_hits[0] += 1
            found.append((frozenset(full), t_all.bit_count())); masks.append(fm)
            return
        for j, (_, i, t) in enumerate(ext):
            rec(head + [i], t, items[j + 1:])

    rec([], (1 << X.shape[0]) - 1, list(range(X.shape[1])))
    out = maximal_from_closed(dict(found))
    if stats is not None:
        stats["lookahead_hits"], stats["candidates"] = lookahead_hits[0], len(found)
    return out


# ===================================================== Partitioning (Savasere et al. 1995)
def partition(X: np.ndarray, mc: int, parts: int = 4, stats: dict | None = None) -> dict:
    """Phase 1: split the DB into `parts` disjoint chunks; mine each chunk's local frequent
    itemsets at the same relative support with tidlist intersections (vertical, as in the
    original). Any globally frequent itemset is locally frequent in >= 1 chunk, so the union
    of local results is a complete candidate set. Phase 2: one more pass computes the global
    support of every candidate and keeps those >= mc."""
    n = X.shape[0]
    rel = mc / n
    bounds = np.linspace(0, n, parts + 1, dtype=int)
    cands = set()
    local_sizes = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        local = eclat(X[a:b], int(np.ceil(rel * (b - a))))
        local_sizes.append(len(local))
        cands |= local.keys()
    tids = vertical(X)
    out = {}
    for c in cands:
        t = -1
        for i in c:
            t &= tids[i]
        s = t.bit_count()
        if s >= mc:
            out[c] = s
    if stats is not None:
        stats["local"], stats["global_candidates"] = local_sizes, len(cands)
    return out
