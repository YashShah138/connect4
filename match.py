"""Tournament match: my agent vs an opponent's agent, 5 games as red + 5 as yellow.

    python3 match.py their_file.py their_function_name
    python3 match.py their_file.py "TheirClass().act"      # class-based agent

Their function must look like  f(board, player) -> column  (the course environment format).
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "env"))
sys.path.insert(0, HERE)
from environment import truly_dynamic_environment  # noqa: E402
from agent import Connect4Agent  # noqa: E402

LIMIT = 300.0  # seconds per agent per game


def load_opponent(path, expr):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("opponent", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return eval(expr, vars(mod))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    path, expr = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    me_name, them_name = "Yash", "Opponent"
    score = {me_name: 0, them_name: 0, "draw": 0}

    for g in range(games):
        me = Connect4Agent(me_name, time_budget=150)
        them = load_opponent(path, expr)          # fresh opponent each game
        my_color = 1 if g < games // 2 else -1
        mine = {"algo": me.act, "name": me_name, "player": my_color, "args": {}}
        theirs = {"algo": them, "name": them_name, "player": -my_color, "args": {}}
        players = [mine, theirs] if my_color == 1 else [theirs, mine]

        print(f"\n=== Game {g + 1}: {players[0]['name']} is red (+1), {players[1]['name']} is yellow (-1) ===")
        res, final, _ = truly_dynamic_environment(players)
        t_me = sum(res["algo_info"][me_name]["time"]) / 1000
        t_them = sum(res["algo_info"][them_name]["time"]) / 1000

        w = res["winner"]
        if t_me > LIMIT and t_them > LIMIT:
            result = "draw"
        elif t_me > LIMIT:
            result = them_name
        elif t_them > LIMIT:
            result = me_name
        elif w == 0:
            result = "draw"
        else:
            result = me_name if w == my_color else them_name
        score[result] += 1
        print(final)
        print(f"-> {result} | time {me_name} {t_me:.1f}s, {them_name} {t_them:.1f}s")

    print("\nFINAL:", score)
    if score[me_name] > games // 2:
        print(f"Winner: {me_name}")
    elif score[them_name] > games // 2:
        print(f"Winner: {them_name}")
    else:
        print("No winner (need more than half the games)")


if __name__ == "__main__":
    main()
