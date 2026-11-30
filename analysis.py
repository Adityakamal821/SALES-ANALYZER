#!/usr/bin/env python3
"""Exam timetable generation using graph coloring with backtracking.

Subjects are vertices. Two subjects that share a student are joined by an edge.
A proper coloring (no edge joins same-colored vertices) is a clash-free
timetable; the fewest colors is the fewest exam slots.

Usage examples:
    python exam_timetable.py                       # school preset
    python exam_timetable.py --preset wheel --trace
    python exam_timetable.py --file students.txt --per-day 3
    python exam_timetable.py --random

Input format (one student per line):
    Name: Subject, Subject, Subject
"""
import argparse
import random
import sys

PRESETS = {
    "school": """Aarav: Maths, Physics, Chemistry
Diya: Maths, Physics, CS
Kabir: Chemistry, Biology, English
Meera: Biology, English, Economics
Ishaan: CS, Economics, Maths
Sara: Physics, English, History
Rohan: History, Economics, Biology
Anya: CS, History, Chemistry""",
    "college": """Neha: Calculus, Algorithms, Databases, Networks
Omar: Calculus, Physics, Statistics
Pia: Algorithms, Databases, Statistics
Quin: Networks, Ethics, Economics
Ravi: Physics, Ethics, Calculus
Sita: Economics, Statistics, Databases
Tara: Algorithms, Ethics, Networks
Uday: Physics, Economics, Algorithms
Vik: Databases, Ethics, Physics""",
    "wheel": """S1: Maths, Physics
S2: Maths, Chemistry
S3: Maths, Biology
S4: Maths, CS
S5: Maths, English
S6: Physics, Chemistry
S7: Chemistry, Biology
S8: Biology, CS
S9: CS, English
S10: English, Physics""",
}

SUBJECT_POOL = ["Maths", "Physics", "Chemistry", "Biology", "English", "History",
                "Geography", "Economics", "CS", "Hindi", "Civics", "Art",
                "Music", "Statistics"]
SESSIONS = ["morning", "afternoon", "evening"]
NODE_LIMIT = 1_500_000
MAX_STEPS = 8000
MAX_SUBJECTS = 14


class SearchLimit(Exception):
    """Raised when the backtracking node budget is exhausted."""


class Problem:
    def __init__(self, text):
        self.names = []      # subject names, in first-seen order
        self.students = []   # list of (student_name, [subjects])
        self._parse(text)
        n = len(self.names)
        self.n = n
        index = {s: i for i, s in enumerate(self.names)}
        self.adj = [[False] * n for _ in range(n)]
        for _, subs in self.students:
            for a in subs:
                for b in subs:
                    if a != b:
                        self.adj[index[a]][index[b]] = True
        self.edges = sum(self.adj[i][j] for i in range(n) for j in range(i + 1, n))

    def _parse(self, text):
        for raw in text.splitlines():
            line = raw.strip()
            if not line or ":" not in line:
                continue
            name, _, rest = line.partition(":")
            subs = list(dict.fromkeys(s.strip() for s in rest.split(",") if s.strip()))
            for s in subs:
                if s not in self.names:
                    self.names.append(s)
            self.students.append((name.strip(), subs))

    def shared_students(self, a, b):
        return [n for n, subs in self.students
                if self.names[a] in subs and self.names[b] in subs]

    def degree(self, v):
        return sum(self.adj[v])


def max_clique_size(p):
    """Size of the largest clique = lower bound on the number of slots."""
    best = 1

    def rec(cands, size):
        nonlocal best
        best = max(best, size)
        for i in range(len(cands)):
            if size + len(cands) - i <= best:
                return
            v = cands[i]
            rec([u for u in cands[i + 1:] if p.adj[v][u]], size + 1)

    rec(list(range(p.n)), 0)
    return best


def greedy_coloring(p):
    """First-free-slot coloring in input order; never reconsiders a choice."""
    col = [-1] * p.n
    for v in range(p.n):
        k = 0
        while any(p.adj[v][u] and col[u] == k for u in range(p.n)):
            k += 1
        col[v] = k
    return col


def solve(p):
    """Find the minimum number of slots by trying k = 1, 2, 3, ... with backtracking.

    Returns (coloring, k, exact, stats, steps) where steps is a list of
    trace events (capped at MAX_STEPS, except the final 'done' event).
    """
    n = p.n
    col = [-1] * n
    order = sorted(range(n), key=lambda v: -p.degree(v))  # busiest subject first
    steps = []
    stats = {"nodes": 0, "back": 0, "truncated": False}

    def rec(kind, v=-1, c=-1, u=-1, k=0, force=False):
        if len(steps) < MAX_STEPS or force:
            steps.append({"t": kind, "v": v, "c": c, "u": u, "k": k, "col": col[:]})
        else:
            stats["truncated"] = True

    def backtrack(i, used, k):
        if i == n:
            return True
        stats["nodes"] += 1
        if stats["nodes"] > NODE_LIMIT:
            raise SearchLimit
        v = order[i]
        # c <= used + 1: never open a new slot before it is needed (kills mirror colorings)
        for c in range(min(k - 1, used + 1) + 1):
            clash = next((x for x in order[:i] if p.adj[v][x] and col[x] == c), None)
            if clash is None:
                col[v] = c
                rec("assign", v, c, k=k)
                if backtrack(i + 1, max(used, c), k):
                    return True
                col[v] = -1
                stats["back"] += 1
                rec("back", v, c, k=k)
            else:
                rec("conflict", v, c, clash, k)
        return False

    try:
        for k in range(1, n + 1):
            rec("k", k=k)
            if backtrack(0, -1, k):
                rec("done", k=k, force=True)
                return col[:], k, True, stats, steps
            rec("fail", k=k)
    except SearchLimit:
        final = greedy_coloring(p)
        k = max(final) + 1
        col[:] = final
        rec("done", k=k, force=True)
        return final, k, False, stats, steps
    raise RuntimeError("unreachable: n slots always suffice")


def describe(p, s, exact):
    n = p.names
    t = s["t"]
    if t == "k":
        return f"Round {s['k']}: can every subject fit into {s['k']} slot{'s' if s['k'] > 1 else ''}?"
    if t == "conflict":
        w = p.shared_students(s["v"], s["u"])
        more = f" and {len(w) - 1} more" if len(w) > 1 else ""
        return (f"{n[s['v']]} can't use Slot {s['c'] + 1}: "
                f"{n[s['u']]} is there and they share {w[0]}{more}.")
    if t == "assign":
        return f"{n[s['v']]} goes into Slot {s['c'] + 1}."
    if t == "back":
        return f"Dead end. Undo {n[s['v']]} and try another slot."
    if t == "fail":
        k = s["k"]
        return f"{k} slot{'s are' if k > 1 else ' is'} not enough. Add one more slot and start again."
    if exact:
        return f"Done. All {p.n} subjects fit in {s['k']} slots, and fewer slots cannot work."
    return "Search limit reached. Showing a valid timetable that may not be the minimum."


def verify(p, col):
    """No student may have two exams in the same slot."""
    for _, subs in p.students:
        slots = [col[p.names.index(x)] for x in subs]
        if len(set(slots)) != len(slots):
            return False
    return True


def print_timetable(p, col, k, per_day):
    days = -(-k // per_day)
    print(f"\n{p.n} subjects and {len(p.students)} students need {k} slot{'s' if k > 1 else ''}, "
          f"which is {days} exam day{'s' if days > 1 else ''} at {per_day} per day.\n")
    for c in range(k):
        subjects = ", ".join(nm for i, nm in enumerate(p.names) if col[i] == c)
        print(f"  Day {c // per_day + 1} {SESSIONS[c % per_day]:<9}: {subjects}")
    print()
    print("Verified: no student has two exams in the same slot."
          if verify(p, col) else "CONFLICT FOUND.")

    print("\nWhat each student sees:")
    for name, subs in p.students:
        exams = sorted(((x, col[p.names.index(x)]) for x in subs), key=lambda e: e[1])
        parts = [f"{x} (Day {c // per_day + 1}, {SESSIONS[c % per_day]})" for x, c in exams]
        print(f"  {name:<8} " + "; ".join(parts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="school")
    ap.add_argument("--file", help="text file with one 'Name: Subject, Subject' per line")
    ap.add_argument("--random", action="store_true", help="generate random data")
    ap.add_argument("--per-day", type=int, choices=[1, 2, 3], default=2, help="exams per day")
    ap.add_argument("--trace", action="store_true", help="print every search step")
    a = ap.parse_args(argv)

    if a.file:
        with open(a.file, encoding="utf-8") as f:
            text = f.read()
    elif a.random:
        n = random.randint(8, 12)
        pool = random.sample(SUBJECT_POOL, n)
        text = "\n".join(f"S{i + 1}: " + ", ".join(random.sample(pool, 3))
                         for i in range(n + 4))
        print("Random data:\n" + text)
    else:
        text = PRESETS[a.preset]

    p = Problem(text)
    if p.n < 2:
        sys.exit('Add at least two subjects, for example "Asha: Maths, Physics".')
    if p.n > MAX_SUBJECTS:
        sys.exit(f"Use {MAX_SUBJECTS} subjects or fewer so the search stays fast.")

    lower = max_clique_size(p)
    col, k, exact, stats, steps = solve(p)

    if a.trace:
        print("\nSearch trace:")
        for i, s in enumerate(steps, 1):
            print(f"  {i:>5}. {describe(p, s, exact)}")
        if stats["truncated"]:
            print(f"  (trace shows the first {MAX_STEPS} steps)")

    print(f"\nSubjects: {p.n}   Clash lines: {p.edges}   "
          f"Slots at least needed: {lower}   "
          f"{'Slots at minimum' if exact else 'Slots found'}: {k}")
    print(f"Placements tried: {stats['nodes']:,}   Times undone: {stats['back']:,}")

    print_timetable(p, col, k, a.per_day)

    gk = max(greedy_coloring(p)) + 1
    print("\nGreedy vs backtracking:")
    print(f"  Greedy, first free slot : {gk} slot{'s' if gk > 1 else ''}")
    print(f"  Backtracking            : {k} slot{'s' if k > 1 else ''}")
    if gk > k:
        print(f"  Greedy never reconsiders, so it wasted {gk - k} slot(s) here.")
    else:
        print("  Greedy happens to match here. Try --preset wheel or --random.")


if __name__ == "__main__":
    main()