"""Build ../book.json with perfect opening moves using the exact C solver.

python3 build_book.py MAX_PLY [WORKERS]

For every position where it is *our* turn (as red and as yellow) up to MAX_PLY stones,
all 7 replies are solved exactly and the best move (fastest win / slowest loss,
ties -> most central) is stored. All opponent replies are expanded. The book is
saved after every level, so it can be stopped at any time.
"""
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.join(HERE, "..", "book.json")
SOLVER = os.path.join(HERE, "solver")
W, H = 7, 6


def board_of(seq):
    b = [[0] * W for _ in range(H)]
    for i, ch in enumerate(seq):
        c = int(ch) - 1
        r = max(r for r in range(H) if b[r][c] == 0)
        b[r][c] = 1 if i % 2 == 0 else -1
    return b


def key_of(b):
    return "".join("".join("x" if v == 1 else "o" if v == -1 else "." for v in row) for row in b)


def mirror_seq(seq):
    return "".join(str(8 - int(ch)) for ch in seq)


def won(b, player):
    for r in range(H):
        for c in range(W):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ok = True
                for k in range(4):
                    rr, cc = r + dr * k, c + dc * k
                    if not (0 <= rr < H and 0 <= cc < W and b[rr][cc] == player):
                        ok = False
                        break
                if ok:
                    return True
    return False


def children(seq):
    b = board_of(seq)
    out = []
    for c in range(W):
        if b[0][c] == 0:
            s = seq + str(c + 1)
            nb = board_of(s)
            out.append((c, s, won(nb, 1 if len(seq) % 2 == 0 else -1)))
    return out


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([SOLVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def solve(self, seq):
        self.p.stdin.write("s" + seq + "\n")
        self.p.stdin.flush()
        return int(self.p.stdout.readline())


_local = threading.local()


def solve(seq):
    if not hasattr(_local, "w"):
        _local.w = Worker()
    return _local.w.solve(seq)


def main():
    max_ply = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, (os.cpu_count() or 4) - 2)
    try:
        book = json.load(open(BOOK))
    except (OSError, ValueError):
        book = {}
    book[key_of(board_of(""))] = 3  # center: known first-player win
    # frontier: positions where it is our turn, by ply. red tree starts at "" , yellow tree at each 1-move position
    levels = {0: [""], 1: [str(c) for c in range(1, 8)]}
    pool = ThreadPoolExecutor(workers)
    for ply in range(0, max_ply + 1):
        frontier = levels.pop(ply, [])
        # dedupe with mirror symmetry
        uniq = {}
        for s in frontier:
            k1, k2 = key_of(board_of(s)), key_of(board_of(mirror_seq(s)))
            uniq.setdefault(min(k1, k2), s)
        frontier = sorted(uniq.values())
        t0 = time.time()
        todo = [s for s in frontier if key_of(board_of(s)) not in book and key_of(board_of(mirror_seq(s))) not in book]
        # child jobs
        jobs = {}
        for s in todo:
            for c, cs, w in children(s):
                if not w:
                    jobs[cs] = None
        futs = {cs: pool.submit(solve, cs) for cs in jobs}
        for cs, f in futs.items():
            jobs[cs] = -f.result()
        for s in todo:
            best, best_c = None, None
            for c, cs, w in children(s):
                v = 99 if w else jobs[cs]
                if best is None or v > best or (v == best and abs(3 - c) < abs(3 - best_c)):
                    best, best_c = v, c
            book[key_of(board_of(s))] = best_c
        # expand: our move from book, then all opponent replies
        nxt = []
        for s in frontier:
            b = board_of(s)
            k = key_of(b)
            if k in book:
                mv = book[k]
                s2 = s + str(mv + 1)
            else:
                mv = book[key_of(board_of(mirror_seq(s)))]
                s2 = mirror_seq(s) + str(mv + 1)
            if won(board_of(s2), 1 if len(s) % 2 == 0 else -1):
                continue
            for c, cs, w in children(s2):
                if not w:
                    nxt.append(cs)
        levels.setdefault(ply + 2, []).extend(nxt)
        tmp = BOOK + ".tmp"
        json.dump(book, open(tmp, "w"))
        os.replace(tmp, BOOK)
        print(f"ply {ply}: {len(frontier)} positions ({len(todo)} new, {len(jobs)} solves) "
              f"in {time.time() - t0:.1f}s; book size {len(book)}", flush=True)


if __name__ == "__main__":
    main()
