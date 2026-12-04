"""Run matches through the course environment: python3 arena.py [opponent] [games]
opponents: random | minimax | self
"""
import os
import sys
import io
import contextlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "env"))
from environment import truly_dynamic_environment  # noqa: E402

from agent import Connect4Agent  # noqa: E402


def act_random(board, player):
    return int(np.random.choice(np.where(board[0] == 0)[0]))


# ---- a typical "assignment" baseline: depth-limited minimax with window heuristic ----
def _windows(board):
    b = board
    for r in range(6):
        for c in range(4):
            yield b[r, c:c + 4]
    for r in range(3):
        for c in range(7):
            yield b[r:r + 4, c]
    for r in range(3):
        for c in range(4):
            yield np.array([b[r + i, c + i] for i in range(4)])
            yield np.array([b[r + 3 - i, c + i] for i in range(4)])


def _heur(board, player):
    s = 0
    for w in _windows(board):
        mine = np.sum(w == player)
        theirs = np.sum(w == -player)
        if mine and theirs:
            continue
        if mine == 4:
            return 10000
        if theirs == 4:
            return -10000
        s += {3: 50, 2: 5}.get(mine, 0) - {3: 60, 2: 5}.get(theirs, 0)
    s += 3 * np.sum(board[:, 3] == player) - 3 * np.sum(board[:, 3] == -player)
    return s


def _drop(board, c, player):
    b = board.copy()
    r = np.max(np.where(b[:, c] == 0)[0])
    b[r, c] = player
    return b


def minimax_agent(board, player, depth=4):
    def mm(b, d, a, be, turn):
        h = _heur(b, player)
        if abs(h) >= 10000 or d == 0 or not (b[0] == 0).any():
            return h, None
        moves = sorted(np.where(b[0] == 0)[0], key=lambda c: abs(3 - c))
        best_m = moves[0]
        if turn == player:
            v = -1e9
            for m in moves:
                x, _ = mm(_drop(b, m, turn), d - 1, a, be, -turn)
                if x > v:
                    v, best_m = x, m
                a = max(a, v)
                if a >= be:
                    break
        else:
            v = 1e9
            for m in moves:
                x, _ = mm(_drop(b, m, turn), d - 1, a, be, -turn)
                if x < v:
                    v, best_m = x, m
                be = min(be, v)
                if a >= be:
                    break
        return v, best_m

    return int(mm(board, depth, -1e9, 1e9, player)[1])


class PerfectAgent:
    """Exact solver opponent (needs book_tools/solver). Random among equally good moves."""
    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([os.path.join(os.path.dirname(os.path.abspath(__file__)), "book_tools", "solver")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.prev = None
        self.seq = ""

    def act(self, board, player):
        # reconstruct move sequence from board differences
        if self.prev is None or np.count_nonzero(board) < np.count_nonzero(self.prev):
            self.seq, self.prev = "", np.zeros_like(board)
        diff = np.argwhere((board != 0) & (self.prev == 0))
        for r, c in sorted(diff.tolist(), key=lambda rc: -rc[0]):
            self.seq += str(c + 1)
        self.p.stdin.write(self.seq + "\n"); self.p.stdin.flush()
        sc = self.p.stdout.readline().split()
        vals = {c: int(v) for c, v in enumerate(sc) if v != "X"}
        best = max(vals.values())
        mv = int(np.random.choice([c for c, v in vals.items() if v == best]))
        self.seq += str(mv + 1)
        self.prev = board.copy()
        r = np.max(np.where(self.prev[:, mv] == 0)[0]); self.prev[r, mv] = player
        return mv


def play_match(opp_name="random", games=10, budget=150.0, opp_budget=None):
    results = {"win": 0, "loss": 0, "draw": 0}
    for g in range(games):
        me = Connect4Agent("Mine", time_budget=budget)
        if opp_name == "random":
            opp = act_random
        elif opp_name == "minimax":
            opp = minimax_agent
        elif opp_name == "perfect":
            opp = PerfectAgent().act
        elif opp_name == "self":
            opp = Connect4Agent("Other", time_budget=opp_budget or budget, use_book=False).act
        else:
            raise ValueError(opp_name)
        my_color = 1 if g < games // 2 else -1
        a = {"algo": me.act, "name": "Mine", "player": my_color, "args": {}}
        b = {"algo": opp, "name": "Opp", "player": -my_color, "args": {}}
        players = [a, b] if my_color == 1 else [b, a]
        with contextlib.redirect_stdout(io.StringIO()):
            res, final, _ = truly_dynamic_environment(players)
        t_me = sum(res["algo_info"]["Mine"]["time"]) / 1000
        t_op = sum(res["algo_info"]["Opp"]["time"]) / 1000
        w = res["winner"]
        outcome = "draw" if w == 0 else ("win" if w == my_color else "loss")
        results[outcome] += 1
        print(f"game {g + 1:2d} me={'red' if my_color == 1 else 'yel'} {outcome:4s} "
              f"turns={res['turns_taken']:2d} my_time={t_me:6.1f}s opp_time={t_op:6.1f}s", flush=True)
    print(results)
    return results


if __name__ == "__main__":
    opp = sys.argv[1] if len(sys.argv) > 1 else "random"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
    play_match(opp, n, budget)
