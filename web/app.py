"""
Web 可视化服务 — 远程查看消消乐关卡设计验证过程

启动: python3 web/app.py
访问: http://0.0.0.0:8080
"""

import sys
from pathlib import Path

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, request, jsonify
import numpy as np
import json

from engine.match3 import Match3Rule
from engine.base import GameState, Move
from level.schema import LevelConfig
from solver.simulator import MonteCarloSimulator, GreedyPlayer, RandomPlayer, HeuristicPlayer
from solver.difficulty import compute_difficulty, difficulty_label
from generator.search_gen import HillClimbGenerator
from generator.random_gen import RandomGenerator

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/simulate', methods=['POST'])
def api_simulate():
    """
    模拟一局游戏，返回每步状态序列（用于回放）
    """
    data = request.json
    level_config = data.get('level_config', {
        "board_width": 7, "board_height": 7, "num_colors": 5,
        "max_moves": 25, "objectives": [{"type": "score", "target": 3000}],
        "seed": 42
    })
    strategy = data.get('strategy', 'greedy')
    seed = data.get('seed', 42)

    rule = Match3Rule(num_colors=level_config.get('num_colors', 5))
    rng = np.random.default_rng(seed)
    state = rule.create_initial_state(level_config, rng=rng)

    strategies = {
        'random': RandomPlayer(),
        'greedy': GreedyPlayer(),
        'heuristic': HeuristicPlayer(),
    }
    player = strategies.get(strategy, GreedyPlayer())

    # 记录每步状态
    steps = []
    steps.append({
        'step': 0,
        'board': state.board.tolist(),
        'score': state.score,
        'moves_left': state.moves_left,
        'move': None,
        'is_won': state.is_won,
        'drop_collected': state.drop_collected,
    })

    step_count = 0
    while not state.is_over:
        valid_moves = rule.get_valid_moves(state)
        if not valid_moves:
            # 尝试洗牌
            state = rule.shuffle_board(state, rng=rng)
            valid_moves = rule.get_valid_moves(state)
            if not valid_moves:
                break

        move = player.choose_move(state, valid_moves, rule, rng)

        # 记录交换前的棋盘状态
        board_before = state.board.tolist()

        # 手动执行交换，记录交换后（消除前）的状态
        import copy as _copy
        swap_state = state.clone()
        swap_board = swap_state.board
        swap_board[move.row1, move.col1], swap_board[move.row2, move.col2] = \
            swap_board[move.row2, move.col2], swap_board[move.row1, move.col1]
        board_after_swap = swap_board.tolist()

        # 找出将要被消除的位置
        eliminated_positions = []
        matches = rule._find_all_matches(swap_board)
        for r, c, color in matches:
            eliminated_positions.append([r, c])

        # 正式执行 move
        state = rule.apply_move(state, move, rng=rng)
        step_count += 1

        # 提取沙子流动信息
        sand_movements = getattr(state, '_sand_movements', [])
        state._sand_movements = []  # 重置

        steps.append({
            'step': step_count,
            'board': state.board.tolist(),
            'board_before': board_before,
            'board_after_swap': board_after_swap,
            'eliminated': eliminated_positions,
            'sand_movements': sand_movements,
            'score': state.score,
            'moves_left': state.moves_left,
            'move': {'r1': move.row1, 'c1': move.col1, 'r2': move.row2, 'c2': move.col2},
            'is_won': state.is_won,
            'drop_collected': state.drop_collected,
        })

    return jsonify({
        'steps': steps,
        'total_steps': step_count,
        'won': state.is_won,
        'final_score': state.score,
    })


@app.route('/api/evaluate', methods=['POST'])
def api_evaluate():
    """评估关卡难度"""
    data = request.json
    level_config = data.get('level_config', {
        "board_width": 7, "board_height": 7, "num_colors": 5,
        "max_moves": 25, "objectives": [{"type": "score", "target": 3000}],
        "seed": 42
    })
    n_simulations = min(data.get('n_simulations', 200), 500)

    rule = Match3Rule(num_colors=level_config.get('num_colors', 5))
    simulator = MonteCarloSimulator(rule)

    report = simulator.evaluate(level_config, n_simulations=n_simulations)
    difficulty = compute_difficulty(report)
    label = difficulty_label(difficulty)

    return jsonify({
        'difficulty_score': round(difficulty, 3),
        'difficulty_label': label,
        'win_rates': {k: round(v, 3) for k, v in report.win_rates.items()},
        'avg_scores': {k: round(v, 1) for k, v in report.avg_scores.items()},
        'avg_moves_used': {k: round(v, 1) for k, v in report.avg_moves_used.items()},
        'n_simulations': n_simulations,
    })


@app.route('/api/generate', methods=['POST'])
def api_generate():
    """生成指定难度的关卡"""
    data = request.json
    target_difficulty = data.get('target_difficulty', 0.5)
    method = data.get('method', 'search')
    constraints = data.get('constraints', {})

    rule = Match3Rule()

    if method == 'search':
        gen = HillClimbGenerator(rule)
        config, actual_diff = gen.generate(
            target_difficulty=target_difficulty,
            constraints=constraints if constraints else None,
            max_iterations=30,
            n_simulations=100,
        )
        return jsonify({
            'level_config': config.to_dict(),
            'actual_difficulty': round(actual_diff, 3),
        })
    else:
        gen = RandomGenerator(rule)
        levels = gen.generate_batch(
            count=1,
            target_difficulty=target_difficulty,
            n_simulations=100,
            constraints=constraints if constraints else None,
        )
        if levels:
            return jsonify({
                'level_config': levels[0].to_dict(),
                'actual_difficulty': target_difficulty,
            })
        else:
            return jsonify({'error': '生成失败，请重试'}), 400


@app.route('/api/step', methods=['POST'])
def api_step():
    """单步执行：给定棋盘状态，返回AI推荐的下一步"""
    data = request.json
    board = np.array(data['board'], dtype=np.int32)
    moves_left = data.get('moves_left', 25)
    score = data.get('score', 0)
    objectives = data.get('objectives', [{"type": "score", "target": 3000}])
    num_colors = data.get('num_colors', 5)

    from engine.base import Objective
    obj_list = [Objective(type=o['type'], target=o['target'], color=o.get('color'))
                for o in objectives]

    state = GameState(
        board=board,
        score=score,
        moves_left=moves_left,
        objectives=obj_list,
    )

    rule = Match3Rule(num_colors=num_colors)
    valid_moves = rule.get_valid_moves(state)

    if not valid_moves:
        return jsonify({'moves': [], 'message': '无合法移动'})

    # 用贪心策略排序所有 moves
    scored_moves = []
    for move in valid_moves:
        sim_state = rule.apply_move(state, move, rng=np.random.default_rng(42))
        score_gain = sim_state.score - state.score
        scored_moves.append({
            'move': {'r1': move.row1, 'c1': move.col1, 'r2': move.row2, 'c2': move.col2},
            'score_gain': score_gain,
        })

    scored_moves.sort(key=lambda x: x['score_gain'], reverse=True)

    return jsonify({
        'moves': scored_moves[:10],  # 返回前10个最优 move
        'total_valid': len(valid_moves),
    })


if __name__ == '__main__':
    print("消消乐关卡设计可视化服务")
    print("访问: http://0.0.0.0:8080")
    app.run(host='0.0.0.0', port=8080, debug=False)
