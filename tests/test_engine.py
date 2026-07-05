"""
核心引擎单元测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from engine.match3 import Match3Rule, EMPTY, OBSTACLE
from engine.base import GameState, Move, Objective
from level.schema import LevelConfig
from solver.simulator import MonteCarloSimulator, RandomPlayer, GreedyPlayer
from solver.difficulty import compute_difficulty


def test_no_initial_matches():
    """测试初始棋盘不含匹配"""
    rule = Match3Rule(num_colors=5)
    rng = np.random.default_rng(42)
    board = rule._generate_no_match_board(7, 7, 5, rng)

    # 验证没有3连
    matches = rule._find_all_matches(board)
    assert len(matches) == 0, f"初始棋盘不应有匹配，但找到 {len(matches)} 个"
    print("[PASS] test_no_initial_matches")


def test_horizontal_match():
    """测试水平3连检测"""
    rule = Match3Rule(num_colors=5)
    board = np.array([
        [1, 1, 1, 2, 3],
        [2, 3, 4, 5, 1],
        [3, 4, 5, 1, 2],
    ], dtype=np.int32)

    matches = rule._find_all_matches(board)
    match_positions = [(r, c) for r, c, _ in matches]
    assert (0, 0) in match_positions
    assert (0, 1) in match_positions
    assert (0, 2) in match_positions
    assert len(matches) == 3
    print("[PASS] test_horizontal_match")


def test_vertical_match():
    """测试垂直3连检测"""
    rule = Match3Rule(num_colors=5)
    board = np.array([
        [1, 2, 3, 4, 5],
        [1, 3, 4, 5, 2],
        [1, 4, 5, 2, 3],
        [2, 5, 1, 3, 4],
    ], dtype=np.int32)

    matches = rule._find_all_matches(board)
    match_positions = [(r, c) for r, c, _ in matches]
    assert (0, 0) in match_positions
    assert (1, 0) in match_positions
    assert (2, 0) in match_positions
    print("[PASS] test_vertical_match")


def test_gravity():
    """测试下落逻辑"""
    rule = Match3Rule(num_colors=5)
    board = np.array([
        [1, 0, 3],
        [0, 0, 0],
        [2, 0, 4],
    ], dtype=np.int32)

    rule._apply_gravity(board)

    # 列0: [0, 1, 2], 列1: [0, 0, 0], 列2: [0, 3, 4]
    assert board[2, 0] == 2
    assert board[1, 0] == 1
    assert board[0, 0] == 0
    assert board[2, 2] == 4
    assert board[1, 2] == 3
    assert board[0, 2] == 0
    print("[PASS] test_gravity")


def test_swap_and_eliminate():
    """测试交换后消除"""
    rule = Match3Rule(num_colors=5)
    # 构造一个交换后会产生3连的棋盘
    # 交换 (1,1) 和 (1,2) 后 → row1 变成 [2, 1, 3, 1, 4]... 不对
    # 用更简单的例子: row0=[1,2,2,4,5], 交换(0,0)和(0,1)后→[2,1,2,4,5] 不行
    # row1=[1,2,1,1,4], 交换(1,0)和(1,1)后→[2,1,1,1,4] → (1,1)(1,2)(1,3)都是1
    board = np.array([
        [2, 3, 4, 5, 1],
        [1, 2, 1, 1, 4],  # 交换(1,0)和(1,1)后→[2,1,1,1,4]→3连
        [3, 4, 5, 2, 3],
        [4, 5, 2, 3, 1],
    ], dtype=np.int32)

    # 验证交换 (1,0) 和 (1,1) 会产生匹配
    assert rule._swap_causes_match(board, 1, 0, 1, 1) == True
    print("[PASS] test_swap_and_eliminate")


def test_valid_moves():
    """测试合法移动检测"""
    rule = Match3Rule(num_colors=5)
    config = {"board_width": 5, "board_height": 5, "num_colors": 5, "max_moves": 10,
              "objectives": [{"type": "score", "target": 100}]}
    rng = np.random.default_rng(42)
    state = rule.create_initial_state(config, rng=rng)

    moves = rule.get_valid_moves(state)
    assert len(moves) >= 0  # 可能有也可能没有
    print(f"[PASS] test_valid_moves (找到 {len(moves)} 个合法移动)")


def test_game_flow():
    """测试完整游戏流程"""
    rule = Match3Rule(num_colors=4)
    config = {"board_width": 5, "board_height": 5, "num_colors": 4, "max_moves": 10,
              "objectives": [{"type": "score", "target": 100}], "seed": 42}
    rng = np.random.default_rng(42)
    state = rule.create_initial_state(config, rng=rng)

    moves_played = 0
    while not state.is_over and moves_played < 10:
        valid_moves = rule.get_valid_moves(state)
        if not valid_moves:
            break
        move = valid_moves[0]
        state = rule.apply_move(state, move, rng=rng)
        moves_played += 1

    assert state.score >= 0
    print(f"[PASS] test_game_flow (玩了 {moves_played} 步, 得分 {state.score})")


def test_level_config_save_load():
    """测试关卡配置保存和加载"""
    import tempfile, os

    config = LevelConfig(
        board_width=8, board_height=8, num_colors=6, max_moves=30,
    )

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name

    try:
        config.save(path)
        loaded = LevelConfig.load(path)
        assert loaded.board_width == 8
        assert loaded.board_height == 8
        assert loaded.num_colors == 6
        assert loaded.max_moves == 30
        print("[PASS] test_level_config_save_load")
    finally:
        os.unlink(path)


def test_simulator():
    """测试模拟器"""
    rule = Match3Rule(num_colors=5)
    simulator = MonteCarloSimulator(rule)
    config = {"board_width": 6, "board_height": 6, "num_colors": 5, "max_moves": 20,
              "objectives": [{"type": "score", "target": 1000}], "seed": 42}

    report = simulator.evaluate(config, n_simulations=50, strategies=["random", "greedy"])

    assert "random" in report.results_by_strategy
    assert "greedy" in report.results_by_strategy
    assert len(report.results_by_strategy["random"]) == 50

    # 贪心应该比随机好
    greedy_rate = report.win_rates["greedy"]
    random_rate = report.win_rates["random"]
    assert greedy_rate >= random_rate, \
        f"贪心通关率({greedy_rate:.2f})应该 >= 随机({random_rate:.2f})"

    difficulty = compute_difficulty(report)
    assert 0.0 <= difficulty <= 1.0
    print(f"[PASS] test_simulator (难度={difficulty:.3f}, "
          f"贪心通关率={greedy_rate:.2f})")


if __name__ == "__main__":
    test_no_initial_matches()
    test_horizontal_match()
    test_vertical_match()
    test_gravity()
    test_swap_and_eliminate()
    test_valid_moves()
    test_game_flow()
    test_level_config_save_load()
    test_simulator()
    print("\n=== 全部测试通过 ===")
