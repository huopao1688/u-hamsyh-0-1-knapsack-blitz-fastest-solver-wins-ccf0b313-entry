"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch from /input/<id>.in, writes answers to /output/<id>.out.
One line per case: the maximum total value of a subset of items whose
total weight is at most W. Exact on every case.

Method, per case (after dropping items heavier than W and items of
value 0, and answering the all-fit case by summation):
  * n <= 22            meet in the middle (halves <= 11 items each).
  * otherwise          branch and bound on the ratio-sorted items:
                       greedy incumbent, exact LP bound from prefix
                       sums (binary search for the break item) -- if
                       the greedy already meets the LP bound it is
                       optimal and the search is skipped -- and
                       reduced-cost pegging, which fixes most items
                       and leaves a small core to search. The core is
                       usually solved by the same packed DP (its
                       packed size is small); a node budget on the
                       search falls back to:
  * fallback           SWAR packed DP over capacities (one Python
                       bigint holds the whole DP row; the per-field
                       max is done with guard-bit arithmetic, so one
                       item costs a handful of C-level bigint ops),
                       SWAR packed DP over values, meet in the middle
                       for n <= 34, or a Pareto-frontier DP.
All fallbacks are exact; the branch and bound only ever prunes with a
valid integer upper bound, so the answer is exact in every path.

Verified locally against the kit's four dev examples (ex1-brief,
ex2-brief, ex3-edges, p1-practice): all match the reference outputs.
"""

import os
from bisect import bisect_right

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

NODE_BUDGET = 1000


def mitm(items, W):
    """Meet in the middle. items: list of (weight, value).

    Subset sums are packed into single ints (weight in the high bits,
    value in the low B bits), so enumeration is int addition and the
    sort is an int sort; the merge is a two-pointer sweep.
    """
    h = len(items) // 2

    def enum(part):
        B = (sum(v for _, v in part)).bit_length() or 1
        mask = (1 << B) - 1
        s = [0]
        for w, v in part:
            p = (w << B) | v
            s += [y for x in s if (y := x + p) >> B <= W]
        s.sort()
        out = []
        mx = -1
        for key in s:
            v = key & mask
            if v > mx:
                out.append((key >> B, v))
                mx = v
        return out

    A = enum(items[:h])
    B = enum(items[h:])
    bw = [w for w, _ in B]
    bv = [v for _, v in B]
    best = 0
    j = -1
    nb = len(bw)
    for wa, va in reversed(A):
        rem = W - wa
        while j + 1 < nb and bw[j + 1] <= rem:
            j += 1
        if j >= 0:
            t = va + bv[j]
            if t > best:
                best = t
    return best


def swar_cap(items, W, tv):
    """SWAR DP over capacities. tv = sum of values (bound on dp fields)."""
    F = W + 1
    B = tv.bit_length() + 1
    ONES = (1 << (F * B)) - 1
    FO = ONES // ((1 << B) - 1)
    H = FO << (B - 1)
    FB = (1 << B) - 1
    dp = 0
    for wi, vi in items:
        sh = wi * B
        added = ((dp << sh) + vi * FO) & (ONES ^ ((1 << sh) - 1))
        t = (dp + H) - added
        m = ((t & H) >> (B - 1)) * FB
        dp = (dp & m) | (added & ~m)
    return (dp >> (W * B)) & FB


def swar_val(items, W, tv, tw):
    """SWAR DP over values: dp[v] = min weight for exact value v."""
    F = tv + 1
    B = tw.bit_length() + 2
    INF = (1 << (B - 2)) - 1
    ONES = (1 << (F * B)) - 1
    FO = ONES // ((1 << B) - 1)
    H = FO << (B - 1)
    FB = (1 << B) - 1
    dp = INF * FO - INF  # every field INF except field 0 = 0
    for wi, vi in items:
        sh = vi * B
        added = ((dp << sh) + wi * FO) & (ONES ^ ((1 << sh) - 1))
        t = (added + H) - dp
        m = ((t & H) >> (B - 1)) * FB
        dp = (dp & m) | (added & ~m)
    # fields with dp[v] <= W: one packed comparison, highest set bit wins.
    C = W * FO
    t = (C + H) - dp
    bits = (t & H) >> (B - 1)
    return (bits.bit_length() - 1) // B if bits else 0


def frontier(items, W):
    """Pareto-frontier DP (exact; slow fallback, rarely used)."""
    states = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in states if a + w <= W]
        merged = []
        i = j = 0
        n1, n2 = len(states), len(new)
        # states and new are both sorted by weight; merge, then prune.
        tmp = []
        while i < n1 and j < n2:
            if states[i][0] <= new[j][0]:
                tmp.append(states[i])
                i += 1
            else:
                tmp.append(new[j])
                j += 1
        tmp.extend(states[i:])
        tmp.extend(new[j:])
        mx = -1
        for w2, v2 in tmp:
            if v2 > mx:
                merged.append((w2, v2))
                mx = v2
        states = merged
    return states[-1][1] if states else 0


def fallback(items, W, tv, tw):
    """Exact fallback dispatch: cheapest SWAR variant, else MITM/frontier."""
    n = len(items)
    bits_cap = (W + 1) * (tv.bit_length() + 1)
    if bits_cap <= 3000000:
        return swar_cap(items, W, tv)
    bits_val = (tv + 1) * (tw.bit_length() + 2)
    if bits_val <= 3000000:
        return swar_val(items, W, tv, tw)
    if n <= 34:
        return mitm(items, W)
    return frontier(items, W)


def solve_case(items, W, tv, tw):
    """items: usable (weight <= W, value > 0) items; total weight > W.
    tv/tw are the items' total value / total weight."""
    n = len(items)
    if n == 1:
        return items[0][1]
    if n <= 22:
        return mitm(items, W)
    # Branch and bound on ratio-sorted items. One fused scan builds the
    # greedy incumbent and the LP break item together (no prefix arrays).
    items = sorted(items, key=lambda t: t[1] / t[0], reverse=True)
    best = 0
    cap = W
    cw = 0
    cv = 0
    b = -1
    PWb = 0
    PVb = 0
    for i, (w, v) in enumerate(items):
        if w <= cap:
            best += v
            cap -= w
        cw += w
        cv += v
        if b < 0 and cw > W:
            b = i
            PWb = cw - w
            PVb = cv - v
    if b < 0:
        return tv
    rem = W - PWb
    wb, vb = items[b]
    LPnum = PVb * wb + rem * vb  # LP value * wb
    if LPnum // wb <= best:
        return best  # greedy already meets the LP bound: optimal
    bestwb = best * wb
    fixed_in_val = 0
    fixed_in_w = 0
    core = []
    tv_core = 0
    for i, (w, v) in enumerate(items):
        if i < b:
            # Any solution without i is worth at most LP - v + w*vb/wb.
            if LPnum - v * wb + w * vb <= bestwb:
                fixed_in_val += v
                fixed_in_w += w
            else:
                core.append((w, v))
                tv_core += v
        elif i == b:
            core.append((w, v))
            tv_core += v
        else:
            # Any solution with i is worth at most LP + v - w*vb/wb.
            if LPnum + v * wb - w * vb <= bestwb:
                pass
            else:
                core.append((w, v))
                tv_core += v
    m = len(core)
    if m == 0:
        return best
    W2 = W - fixed_in_w
    # Small packed DP on the core beats searching it: exact, and the
    # max() with the incumbent covers the case where the greedy (which
    # need not contain every fixed-in item) already is optimal.
    if (W2 + 1) * (tv_core.bit_length() + 1) <= 200000:
        return max(fixed_in_val + swar_cap(core, W2, tv_core), best)
    best2 = best - fixed_in_val
    PW2 = [0] * (m + 1)
    PV2 = [0] * (m + 1)
    for i, (w, v) in enumerate(core):
        PW2[i + 1] = PW2[i] + w
        PV2[i + 1] = PV2[i] + v
    nodes = 0
    stack = [(0, W2, 0)]
    br = bisect_right
    while stack:
        d, cap2, val = stack.pop()
        nodes += 1
        if nodes > NODE_BUDGET:
            return fallback(items, W, tv, tw)
        if d >= m:
            continue
        base = PW2[d]
        k = br(PW2, base + cap2, d, m + 1)
        if k - 1 >= d:
            rem2 = cap2 - (PW2[k - 1] - PW2[d])
            ub = val + (PV2[k - 1] - PV2[d])
            if rem2 > 0 and k - 1 < m:
                w, v = core[k - 1]
                ub += -(-rem2 * v // w)
        else:
            ub = val
        if ub <= best2:
            continue
        w, v = core[d]
        stack.append((d + 1, cap2, val))
        if w <= cap2:
            nv = val + v
            if nv > best2:
                best2 = nv
            stack.append((d + 1, cap2 - w, nv))
    return fixed_in_val + best2


def main():
    names = os.listdir(IN_DIR)
    name = names[0]
    cid = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(IN_DIR, name), "rb") as f:
        nums = list(map(int, f.read().split()))
    T = nums[0]
    p = 1
    out = []
    for _ in range(T):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        tw = 0
        tv = 0
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v:
                items.append((w, v))
                tw += w
                tv += v
        if not items:
            out.append("0")
        elif tw <= W:
            out.append(str(tv))
        else:
            out.append(str(solve_case(items, W, tv, tw)))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, cid + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
