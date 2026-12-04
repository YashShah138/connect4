# Connect-4 tournament agent

Files to share with an opponent: `agent.py` and `book.json.gz` (1 MB; or the 12 MB `book.json`) — put them next to `environment.py`.
`agent.py` needs only the Python standard library (3.8+); it also runs without `book.json`, just weaker in the opening.

```python
from environment import truly_dynamic_environment
from agent import Connect4Agent

me = Connect4Agent("Yash", time_budget=150)   # max seconds of thinking per game (rule limit: 300)

players = [
    {"algo": me.act,       "name": "Yash",     "player": +1, "args": {}},
    {"algo": their_agent,  "name": "Opponent", "player": -1, "args": {}},
]
result, board, boards = truly_dynamic_environment(players)
```

A plain function is also exported: `from agent import act` → `act(board, player)`.
The agent detects when a new game starts (fewer stones than last call) and resets its clock,
so one instance can be reused across all 10 games.

Settings: `time_budget` (default 150 s/game, raise to ~250 for max strength),
`max_move_time` (default 15 s), `verbose=True` prints depth/score per move.

## How it works
- Bitboard negamax with alpha-beta, transposition table, iterative deepening.
- Prunes with immediate wins, forced blocks and never playing directly under an opponent threat.
- Heuristic: threat parity (odd/even-row threats, Allis' zugzwang rule), stacked threats, cell weights.
- Search reaches the end of the game in the midgame → plays perfectly from there.
- `book.json`: perfect moves for every position reachable in our games up to 16 stones (250k positions),
  computed offline with an exact C solver (`book_tools/solver.c`, `build_book.py`).

## Testing
`python3 arena.py random 10` · `python3 arena.py minimax 10` · `python3 arena.py self 10` · `python3 arena.py perfect 10`
(`perfect` = exact solver opponent; needs `book_tools/solver`, build with `clang -O3 -o book_tools/solver book_tools/solver.c`)
