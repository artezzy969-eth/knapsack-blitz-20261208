#!/usr/bin/env python3
"""0/1 knapsack solver — exact, stdlib only, speed-tuned pure Python.

Grader contract (competition.yaml rules): the entry reads its batch of
test cases from /input/<id>.in, the only file in /input, and writes its
answers to /output/<id>.out. Standard input is closed and standard
output is not read. The batch format is: first line T, then per case a
line with N and W, then N lines of weight and value. Writes one line per
case: the exact optimal total value within capacity W. When /input is
absent (local testing only), it falls back to stdin/stdout.

Method per case (exact in every branch):
  * trivial preprocessing: zero-weight positive-value items are always taken,
    non-positive-value items and items heavier than W are dropped, and if all
    remaining items fit the answer is their total value;
  * N <= 34: meet-in-the-middle (Horowitz-Sahni) with a Pareto-pruned half;
  * otherwise: exact branch and bound with an integer-exact fractional
    bound first (fast on random instances, node-budgeted), then sparse
    Pareto-frontier DP, then DP by value / by weight, and branch and bound
    unbounded as the last resort.
"""
import sys
from bisect import bisect_right


def _mitm(items, W):
    """Meet-in-the-middle for small N."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    def enum(part):
        subs = [(0, 0)]
        for w, v in part:
            subs += [(w0 + w, v0 + v) for (w0, v0) in subs if w0 + w <= W]
        return subs

    A = enum(left)
    B = enum(right)
    B.sort()
    bw = []
    bv = []
    best = -1
    for w, v in B:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for w, v in A:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = v + bv[i]
            if tot > ans:
                ans = tot
    return ans


def _dp_weight(items, W):
    """DP by weight, vectorised: dp[x] = best value with weight at most x."""
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W:
            continue
        shifted = [x + v for x in dp[:W + 1 - w]]
        dp[w:] = list(map(max, dp[w:], shifted))
    return dp[W]


def _dp_value(items, W, total_v):
    """DP by value: dp[x] = min weight achieving value x (INF if impossible)."""
    INF = 10 ** 30
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        shifted = [x + w for x in dp[:total_v + 1 - v]]
        dp[v:] = list(map(min, dp[v:], shifted))
    ans = 0
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            ans = x
            break
    return ans


def _frontier(items, W, cap, work_budget=3000000):
    """Sparse Pareto-frontier DP. Returns None if the frontier exceeds cap
    or the merged work exceeds work_budget (caller falls back)."""
    ws = [0]
    vs = [0]
    work = 0
    for w, v in items:
        cand = [(w0 + w, v0 + v) for w0, v0 in zip(ws, vs) if w0 + w <= W]
        if not cand:
            continue
        work += len(ws) + len(cand)
        if work > work_budget:
            return None
        # Merge the two weight-sorted lists in one pass, keeping max value
        # per weight and pruning to strictly increasing values (Pareto only).
        nws = []
        nvs = []
        best = -1
        i = 0
        j = 0
        n_old = len(ws)
        n_new = len(cand)
        while i < n_old and j < n_new:
            ow, ov = ws[i], vs[i]
            cw, cv = cand[j]
            if ow < cw:
                mw, mv = ow, ov
                i += 1
            elif ow > cw:
                mw, mv = cw, cv
                j += 1
            else:
                mw = ow
                mv = ov if ov >= cv else cv
                i += 1
                j += 1
            if mv > best:
                best = mv
                nws.append(mw)
                nvs.append(mv)
        while i < n_old:
            if vs[i] > best:
                best = vs[i]
                nws.append(ws[i])
                nvs.append(vs[i])
            i += 1
        while j < n_new:
            cw, cv = cand[j]
            if cv > best:
                best = cv
                nws.append(cw)
                nvs.append(cv)
            j += 1
        ws, vs = nws, nvs
        if len(ws) > cap:
            return None
    return vs[-1] if vs else 0


def _branch_bound(items, W, node_budget=None):
    """Exact branch and bound with a fractional-knapsack upper bound.

    Items are sorted by value density; prefix sums make the bound O(log n)
    per node via binary search. All bound arithmetic is integer-exact, so
    pruning can never cut the optimum. Returns None if node_budget is
    exceeded (caller falls back to another exact method).
    """
    order = sorted(items, key=lambda it: (it[1] / it[0], it[1]), reverse=True)
    n = len(order)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i, (w, v) in enumerate(order):
        pref_w[i + 1] = pref_w[i] + w
        pref_v[i + 1] = pref_v[i] + v
    # greedy incumbent
    best = 0
    rem = W
    for w, v in order:
        if w <= rem:
            rem -= w
            best += v
    nodes = 0
    stack = [(0, W, 0)]
    while stack:
        idx, cap, val = stack.pop()
        nodes += 1
        if node_budget is not None and nodes > node_budget:
            return None
        if val > best:
            best = val
        if idx >= n or cap <= 0:
            continue
        base_w = pref_w[idx]
        base_v = pref_v[idx]
        k = bisect_right(pref_w, base_w + cap, idx, n + 1) - 1
        whole = pref_v[k] - base_v
        c = cap - (pref_w[k] - base_w)
        if k < n:
            wk, vk = order[k]
            # prune iff val + whole + vk*c/wk <= best, in exact integers
            if (val + whole - best) * wk + vk * c <= 0:
                continue
        elif val + whole <= best:
            continue
        w, v = order[idx]
        stack.append((idx + 1, cap, val))          # exclude (explored last)
        if w <= cap:
            stack.append((idx + 1, cap - w, val + v))  # include first
    return best


def knapsack(items, W):
    base = 0
    kept = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= 0:
            if v > 0:
                base += v
            continue
        if v <= 0 or w > W:
            continue
        kept.append((w, v))
        total_w += w
        total_v += v
    if not kept:
        return base
    if total_w <= W:
        return base + total_v
    n = len(kept)
    if n <= 34:
        return base + _mitm(kept, W)
    # Branch and bound first: on random instances the fractional bound is
    # tight and it finishes in few nodes; the node budget bounds the cost
    # on adversarial cases, which then fall through to the other methods.
    ans = _branch_bound(kept, W, node_budget=300000)
    if ans is not None:
        return base + ans
    ans = _frontier(kept, W, 50000)
    if ans is not None:
        return base + ans
    if total_v <= 2000000:
        return base + _dp_value(kept, W, total_v)
    if W <= 2000000:
        return base + _dp_weight(kept, W)
    return base + _branch_bound(kept, W)


def _read_input():
    """Read the case batch, returning (raw_bytes, out_path or None).

    Uses $MAKEFUN_INPUT_DIR (the mount at /input in the grader; the
    staged host directory under the process driver) when it holds a
    file, with answers going to $MAKEFUN_OUTPUT_DIR/<id>.out; falls
    back to /input and /output, then to stdin/stdout for local testing.
    """
    import os
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        names = sorted(
            n for n in os.listdir(in_dir)
            if os.path.isfile(os.path.join(in_dir, n))
        )
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as f:
                raw = f.read()
            stem = name.rsplit(".", 1)[0] if "." in name else name
            return raw, os.path.join(out_dir, stem + ".out")
    return sys.stdin.buffer.read(), None


def solve():
    raw, out_path = _read_input()
    data = list(map(int, raw.split()))
    if not data:
        if out_path is not None:
            import os
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w") as f:
                f.write("")
        return
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        n = data[pos]
        W = data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((data[pos], data[pos + 1]))
            pos += 2
        out.append(str(knapsack(items, W)))
    text = "\n".join(out)
    if out_path is not None:
        import os
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text + "\n")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    solve()
