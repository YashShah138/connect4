import gzip
import json
import os
import time

WIDTH, HEIGHT = 7, 6
H1 = HEIGHT + 1
SIZE = WIDTH * HEIGHT

MATE = 100000          # win score = MATE - (number of stones when the win happens)
MATE_THRESHOLD = MATE - 100

BOTTOM = sum(1 << (c * H1) for c in range(WIDTH))
BOARD_MASK = BOTTOM * ((1 << HEIGHT) - 1)
COL_MASK = [((1 << HEIGHT) - 1) << (c * H1) for c in range(WIDTH)]
TOP_CELL = [1 << (HEIGHT - 1 + c * H1) for c in range(WIDTH)]
BOTTOM_CELL = [1 << (c * H1) for c in range(WIDTH)]
CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]

# rows (from bottom) 0,2,4 are Allis' "odd" rows (1st, 3rd, 5th)
ODD_ROWS = sum(1 << (c * H1 + r) for c in range(WIDTH) for r in (0, 2, 4))
EVEN_ROWS = BOARD_MASK ^ ODD_ROWS

# number of 4-in-a-row lines through each cell (classic evaluation table), rows from top
_CELL_TABLE = [
    [3, 4, 5, 7, 5, 4, 3],
    [4, 6, 8, 10, 8, 6, 4],
    [5, 8, 11, 13, 11, 8, 5],
    [5, 8, 11, 13, 11, 8, 5],
    [4, 6, 8, 10, 8, 6, 4],
    [3, 4, 5, 7, 5, 4, 3],
]
_w = {}
for _i in range(HEIGHT):
    for _c in range(WIDTH):
        _w.setdefault(_CELL_TABLE[_i][_c], 0)
        _w[_CELL_TABLE[_i][_c]] |= 1 << (_c * H1 + (HEIGHT - 1 - _i))
WEIGHT_MASKS = sorted(_w.items())

try:
    popcount = int.bit_count  # Python 3.10+
except AttributeError:  # pragma: no cover
    def popcount(x):
        return bin(x).count("1")


class _Timeout(Exception):
    pass


# --------------------------------------------------------------------------- #
# bitboard helpers
# --------------------------------------------------------------------------- #

def winning_spots(p, mask):
    """Empty cells where the player owning stones `p` would complete four."""
    r = (p << 1) & (p << 2) & (p << 3)
    for s in (H1, HEIGHT, HEIGHT + 2):
        t = (p << s) & (p << (2 * s))
        r |= t & (p << (3 * s))
        r |= t & (p >> s)
        t = (p >> s) & (p >> (2 * s))
        r |= t & (p << s)
        r |= t & (p >> (3 * s))
    return r & (BOARD_MASK ^ mask)


def has_won(p):
    for s in (H1, HEIGHT, HEIGHT + 2, 1):
        m = p & (p >> s)
        if m & (m >> (2 * s)):
            return True
    return False


def board_to_bits(board, player):
    """Course board (row 0 = top, +1 red, -1 yellow) -> (my stones, mask, n stones)."""
    rows = board.tolist() if hasattr(board, "tolist") else board
    me = 0
    mask = 0
    n = 0
    for i in range(HEIGHT):
        r = HEIGHT - 1 - i
        row = rows[i]
        for c in range(WIDTH):
            v = row[c]
            if v != 0:
                bit = 1 << (c * H1 + r)
                mask |= bit
                n += 1
                if v == player:
                    me |= bit
    return me, mask, n


def bits_key(p, mask):
    return p + mask + BOTTOM  # unique per position (Pons' key)


def mirror_bits(x):
    out = 0
    for c in range(WIDTH):
        out |= ((x >> (c * H1)) & 0x7F) << ((WIDTH - 1 - c) * H1)
    return out


def move_string_key(board):
    """Canonical text key used by the opening book: column heights + cells."""
    rows = board.tolist() if hasattr(board, "tolist") else board
    return "".join("".join("x" if v == 1 else "o" if v == -1 else "." for v in row) for row in rows)


# --------------------------------------------------------------------------- #
# the searcher
# --------------------------------------------------------------------------- #

class Searcher:
    def __init__(self):
        self.tt = {}
        self.nodes = 0
        self.deadline = None
        self.history = [[0] * WIDTH for _ in range(2)]

    # heuristic from the point of view of the side to move
    def evaluate(self, p, mask, n):
        o = p ^ mask
        my_t = winning_spots(p, mask)
        op_t = winning_spots(o, mask)
        if n & 1 == 0:      # side to move is the first player
            my_good, op_good = ODD_ROWS, EVEN_ROWS
        else:
            my_good, op_good = EVEN_ROWS, ODD_ROWS
        score = 0
        score += 36 * popcount(my_t & my_good) + 14 * popcount(my_t & op_good)
        score -= 36 * popcount(op_t & op_good) + 14 * popcount(op_t & my_good)
        # threat stacked directly above own threat = deadly
        score += 60 * popcount(my_t & (my_t >> 1))
        score -= 60 * popcount(op_t & (op_t >> 1))
        for w, m in WEIGHT_MASKS:
            score += w * (popcount(p & m) - popcount(o & m))
        return score

    def negamax(self, p, mask, n, depth, alpha, beta):
        self.nodes += 1
        if (self.nodes & 2047) == 0 and self.deadline is not None and time.perf_counter() > self.deadline:
            raise _Timeout()

        possible = (mask + BOTTOM) & BOARD_MASK
        if winning_spots(p, mask) & possible:
            return MATE - (n + 1)

        o = p ^ mask
        opp_win = winning_spots(o, mask)
        forced = possible & opp_win
        if forced:
            if forced & (forced - 1):
                return -(MATE - (n + 2))
            possible = forced
        nonlosing = possible & ~(opp_win >> 1)
        if not nonlosing:
            return -(MATE - (n + 2))
        if n >= SIZE - 2:
            return 0

        # mate distance pruning
        hi = MATE - (n + 3)
        if beta > hi:
            beta = hi
            if alpha >= beta:
                return beta
        lo = -(MATE - (n + 4))
        if alpha < lo:
            alpha = lo
            if alpha >= beta:
                return alpha

        if depth <= 0:
            return self.evaluate(p, mask, n)

        key = p + mask
        entry = self.tt.get(key)
        tt_move = -1
        if entry is not None:
            e_depth, e_flag, e_val, tt_move = entry
            if e_depth >= depth or (e_flag == 1 and e_val > MATE_THRESHOLD) or (e_flag == 2 and e_val < -MATE_THRESHOLD):
                if e_flag == 0:
                    return e_val
                if e_flag == 1:      # lower bound
                    if e_val > alpha:
                        alpha = e_val
                else:                # upper bound
                    if e_val < beta:
                        beta = e_val
                if alpha >= beta:
                    return e_val

        # move ordering
        hist = self.history[n & 1]
        moves = []
        for c in CENTER_ORDER:
            mv = nonlosing & COL_MASK[c]
            if mv:
                if c == tt_move:
                    moves.append((1 << 30, c, mv))
                else:
                    sc = popcount(winning_spots(p | mv, mask)) * 1000 + hist[c] + (3 - abs(3 - c))
                    moves.append((sc, c, mv))
        moves.sort(reverse=True)

        orig_alpha = alpha
        best = -MATE * 2
        best_c = moves[0][1]
        nd = depth - 1
        for _, c, mv in moves:
            v = -self.negamax(o, mask | mv, n + 1, nd, -beta, -alpha)
            if v > best:
                best = v
                best_c = c
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        hist[c] += depth * depth
                        break

        if best <= orig_alpha:
            flag = 2
        elif best >= beta:
            flag = 1
        else:
            flag = 0
        self.tt[key] = (depth, flag, best, best_c)
        return best

    def search_root(self, p, mask, n, time_limit, verbose=False):
        """Return (column, score, depth_reached, proven)."""
        start = time.perf_counter()
        self.deadline = start + time_limit
        self.nodes = 0
        if len(self.tt) > 3_000_000:
            self.tt.clear()

        possible = (mask + BOTTOM) & BOARD_MASK
        legal = [c for c in CENTER_ORDER if possible & COL_MASK[c]]

        # immediate win
        wins = winning_spots(p, mask) & possible
        for c in legal:
            if wins & COL_MASK[c]:
                return c, MATE - (n + 1), 0, True

        o = p ^ mask
        opp_win = winning_spots(o, mask)
        forced = possible & opp_win
        if forced:
            cand = [c for c in legal if forced & COL_MASK[c]]
            if len(cand) > 1:              # lost anyway, block one
                return cand[0], -(MATE - (n + 2)), 0, True
            if len(cand) == 1 and len(legal) == 1:
                return cand[0], 0, 0, True
            possible_nl = forced
        else:
            possible_nl = possible
        nonlosing = possible_nl & ~(opp_win >> 1)
        cand = [c for c in legal if nonlosing & COL_MASK[c]]
        if not cand:
            # every move loses immediately; pick a forced block or anything
            fb = [c for c in legal if possible_nl & COL_MASK[c]]
            return (fb or legal)[0], -(MATE - (n + 2)), 0, True
        if len(cand) == 1:
            return cand[0], 0, 0, False

        empties = SIZE - n
        best_c, best_v, reached, proven = cand[0], 0, 0, False
        depth = 1
        while depth <= empties:
            try:
                scores = {}
                alpha, beta = -MATE * 2, MATE * 2
                # order root moves: previous best first
                order = sorted(cand, key=lambda c: (c != best_c, abs(3 - c)))
                it_best_c, it_best_v = order[0], -MATE * 2
                for c in order:
                    mv = nonlosing & COL_MASK[c]
                    v = -self.negamax(o, mask | mv, n + 1, depth - 1, -beta, -alpha)
                    scores[c] = v
                    if v > it_best_v:
                        it_best_v, it_best_c = v, c
                        if v > alpha:
                            alpha = v
                best_c, best_v, reached = it_best_c, it_best_v, depth
            except _Timeout:
                break
            elapsed = time.perf_counter() - start
            if verbose:
                print(f"  depth {depth:2d} best {best_c} score {best_v:7d} nodes {self.nodes:8d} t={elapsed:.2f}s")
            if abs(best_v) > MATE_THRESHOLD or depth >= empties:
                proven = True
                break
            # a decisive result: every other move is a proven loss
            if all(scores[c] < -MATE_THRESHOLD for c in cand if c != best_c):
                break
            if elapsed > time_limit * 0.45:
                break
            depth += 1
        self.deadline = None
        return best_c, best_v, reached, proven


# --------------------------------------------------------------------------- #
# the agent
# --------------------------------------------------------------------------- #

_BOOK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "book.json")


def _load_book():
    for path, opener in ((_BOOK_PATH, open), (_BOOK_PATH + ".gz", gzip.open)):
        try:
            with opener(path, "rt") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


_BOOK = _load_book()   # loaded once at import time (not counted against the move clock)


class Connect4Agent:
    def __init__(self, name="Connect4Agent", time_budget=150.0, max_move_time=15.0, use_book=True, verbose=False):
        """time_budget: max seconds this agent spends thinking in one game (limit is 300)."""
        self.name = name
        self.time_budget = time_budget
        self.max_move_time = max_move_time
        self.verbose = verbose
        self.book = _BOOK if use_book else {}
        self.searcher = Searcher()
        self.used = 0.0
        self.last_n = 99

    def _book_move(self, board, legal):
        if not self.book:
            return None
        key = move_string_key(board)
        mv = self.book.get(key)
        if mv is None:
            mkey = move_string_key([row[::-1] for row in (board.tolist() if hasattr(board, "tolist") else board)])
            mv = self.book.get(mkey)
            if mv is not None:
                mv = WIDTH - 1 - mv
        if mv is not None and mv in legal:
            return mv
        return None

    def act(self, board, player):
        t0 = time.perf_counter()
        p, mask, n = board_to_bits(board, player)
        if n < self.last_n or n <= 1:       # new game
            self.used = 0.0
            if n < self.last_n:
                self.searcher.tt.clear()
        self.last_n = n

        possible = (mask + BOTTOM) & BOARD_MASK
        legal = [c for c in range(WIDTH) if possible & COL_MASK[c]]
        if not legal:
            return 0

        mv = self._book_move(board, legal)
        if mv is not None:
            if self.verbose:
                print(f"[{self.name}] book move {mv}")
        else:
            remaining = self.time_budget - self.used
            my_moves_left = max(1, (SIZE - n + 1) // 2)
            # front-load: assume the game ends well before the board is full
            est = max(3.0, my_moves_left * 0.55)
            limit = min(self.max_move_time, max(0.05, remaining / est))
            limit = max(0.05, min(limit, remaining - 1.0))
            mv, score, depth, proven = self.searcher.search_root(p, mask, n, limit, verbose=self.verbose)
            if self.verbose:
                tag = "proven" if proven else "heur"
                print(f"[{self.name}] move {mv} score {score} depth {depth} ({tag}) "
                      f"limit {limit:.2f}s nodes {self.searcher.nodes}")
        self.used += time.perf_counter() - t0
        return int(mv)


_default_agent = None


def act(board, player):
    """Function-style agent: act(board, player) -> column index."""
    global _default_agent
    if _default_agent is None:
        _default_agent = Connect4Agent()
    return _default_agent.act(board, player)
