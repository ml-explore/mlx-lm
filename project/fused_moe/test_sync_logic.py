"""Scheduler simulation of the single-dispatch synchronization (no GPU needed).

Models the GPU as: threadgroups are launched in index order, at most `resident`
run at once, a running threadgroup is never descheduled, and the order in which
running threadgroups make progress is random. Checks
  v8 (ordered queue + per-expert ready flags): always finishes, for ANY resident
     limit >= 1, and never lets a down tile run before its expert's gate_up tiles;
  v9 (global barriers, NP persistent threadgroups): finishes when NP <= resident,
     and deadlocks (all running threadgroups spin, the rest can never launch)
     when NP > resident -- which is why the kernel bounds its spins.

  python fused_moe/test_sync_logic.py
"""

import random


def items(nprep, slots, nt1, nt2):
    out = [("prep", None)] * nprep
    out += [("gate_up", s) for s in range(slots) for _ in range(nt1)]
    out += [("down", s) for s in range(slots) for _ in range(nt2)]
    return out


def items_lagged(nprep, slots, nt1, nt2):
    """v10's claim order: gu(0) | gu(1) down(0) | gu(2) down(1) | ... | down(slots-1)."""
    out = [("prep", None)] * nprep + [("gate_up", 0)] * nt1
    for g in range(1, slots):
        out += [("gate_up", g)] * nt1 + [("down", g - 1)] * nt2
    return out + [("down", slots - 1)] * nt2


def sim_v8(work, nprep, nt1, resident, rng):
    n = len(work)
    queue = 0
    prep_done = 0
    ready = {}
    done_gu = set()
    launched, running, finished = 0, [], 0
    order_ok = True
    for _ in range(50 * n + 1000):
        while launched < n and len(running) < resident:   # in-order launch
            running.append({"item": None})
            launched += 1
        if finished == n:
            return True, order_ok
        tg = rng.choice(running)
        if tg["item"] is None:                              # claim from the queue
            tg["item"] = queue
            queue += 1
            continue
        kind, s = work[tg["item"]]
        if kind == "prep":
            prep_done += 1
        elif kind == "gate_up":
            if prep_done < nprep:
                continue                                    # spin
            ready[s] = ready.get(s, 0) + 1
            done_gu.add(tg["item"])
        else:
            if prep_done < nprep or ready.get(s, 0) < nt1:
                continue                                    # spin
            order_ok &= ready[s] == nt1
        running.remove(tg)
        finished += 1
    return False, order_ok


def sim_v9(work, nprep, n_gu, np_, resident, rng):
    phases = [[i for i, w in enumerate(work) if w[0] == k] for k in ("prep", "gate_up", "down")]
    arrivals = 0
    launched, running = 0, []
    total_steps = 0
    for _ in range(50 * len(work) + 1000):
        while launched < np_ and len(running) < resident:
            running.append({"tg": launched, "phase": 0, "waiting": False})
            launched += 1
        if not running and launched == np_:
            return True
        tg = rng.choice(running)
        if tg["waiting"]:                                   # spin at the barrier
            if arrivals >= np_ * tg["phase"]:
                tg["waiting"] = False
            continue
        if tg["phase"] == 3:
            running.remove(tg)
            continue
        # do this threadgroup's share of the phase, then arrive at the barrier
        tg["phase"] += 1
        if tg["phase"] < 3:
            arrivals += 1
            tg["waiting"] = True
        total_steps += 1
    return False


def main():
    rng = random.Random(0)
    # Granite at 8 rows: 96 prep chunks, 40 slots, 64 gate_up and 192 down tiles per slot
    shapes = [(96, 40, 64, 192), (128, 64, 96, 256), (8, 3, 4, 6)]
    for nprep, slots, nt1, nt2 in shapes:
        work = items(nprep, slots, nt1, nt2)
        for resident in (1, 2, 7, 64, 10_000):
            for trial in range(3):
                ok, order_ok = sim_v8(work, nprep, nt1, resident, rng)
                assert ok, f"v8 deadlocked: shape {nprep, slots, nt1, nt2}, resident {resident}"
                assert order_ok, "v8 ran a down tile before its expert's gate_up tiles"
    print("v8: finished for every resident limit (1 .. 10000), dependencies respected")
    for nprep, slots, nt1, nt2 in shapes:
        work = items_lagged(nprep, slots, nt1, nt2)
        assert sorted(map(str, work)) == sorted(map(str, items(nprep, slots, nt1, nt2))), "v10 order is not a permutation"
        for resident in (1, 2, 7, 64, 10_000):
            ok, order_ok = sim_v8(work, nprep, nt1, resident, rng)
            assert ok and order_ok, f"v10 failed: resident {resident}"
    print("v10: finished for every resident limit (1 .. 10000), dependencies respected")

    work = items(8, 3, 4, 6)
    for np_, resident in [(4, 4), (4, 8), (8, 4), (80, 79)]:
        ok = sim_v9(work, 8, 12, np_, resident, rng)
        expect = np_ <= resident
        assert ok == expect, (np_, resident, ok)
        print(f"v9: NP={np_:3d} resident={resident:3d} -> {'finished' if ok else 'DEADLOCK (bounded spin trips)'}")


if __name__ == "__main__":
    main()
