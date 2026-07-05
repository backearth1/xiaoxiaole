"""
Monte Carlo 模拟器 — 通过模拟不同策略的玩家来评估关卡难度

核心思想：
- 用不同水平的 AI 玩家模拟游戏
- 统计通关率、步数分布、分数分布
- 作为关卡设计验证的核心工具
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from abc import ABC, abstractmethod

from engine.base import GameRule, GameState, Move
from level.schema import LevelConfig


# ==================== 玩家策略 ====================

class PlayerStrategy(ABC):
    """玩家策略抽象基类"""

    @abstractmethod
    def choose_move(self, state: GameState, valid_moves: List[Move], rule: GameRule,
                    rng: np.random.Generator) -> Move:
        pass


class RandomPlayer(PlayerStrategy):
    """随机玩家：随机选一个合法操作"""

    def choose_move(self, state: GameState, valid_moves: List[Move], rule: GameRule,
                    rng: np.random.Generator) -> Move:
        idx = rng.integers(0, len(valid_moves))
        return valid_moves[idx]


class GreedyPlayer(PlayerStrategy):
    """贪心玩家：选择消除数量最多的操作"""

    def choose_move(self, state: GameState, valid_moves: List[Move], rule: GameRule,
                    rng: np.random.Generator) -> Move:
        best_move = valid_moves[0]
        best_score = -1

        for move in valid_moves:
            # 模拟这一步
            new_state = rule.apply_move(state, move, rng=np.random.default_rng(42))
            score_gain = new_state.score - state.score
            if score_gain > best_score:
                best_score = score_gain
                best_move = move

        return best_move


class HeuristicPlayer(PlayerStrategy):
    """
    启发式玩家：综合考虑即时得分和连锁潜力

    比 GreedyPlayer 更强：不只看即时消除数，还评估消除后棋盘状态的潜力。
    """

    def __init__(self, lookahead_weight: float = 0.3):
        self.lookahead_weight = lookahead_weight

    def choose_move(self, state: GameState, valid_moves: List[Move], rule: GameRule,
                    rng: np.random.Generator) -> Move:
        best_move = valid_moves[0]
        best_value = -float('inf')

        for move in valid_moves:
            sim_rng = np.random.default_rng(42)
            new_state = rule.apply_move(state, move, rng=sim_rng)
            immediate_score = new_state.score - state.score

            # 评估新棋盘的潜力（有多少可能的 moves）
            future_moves = rule.get_valid_moves(new_state)
            potential = len(future_moves)

            value = immediate_score + self.lookahead_weight * potential * 10
            if value > best_value:
                best_value = value
                best_move = move

        return best_move


# ==================== 模拟结果 ====================

@dataclass
class SimulationResult:
    """单次模拟结果"""
    won: bool
    final_score: int
    moves_used: int
    max_chain: int = 0


@dataclass
class DifficultyReport:
    """难度评估报告"""
    level_config: dict
    n_simulations: int
    # 按策略分组的结果
    results_by_strategy: Dict[str, List[SimulationResult]] = field(default_factory=dict)

    @property
    def win_rates(self) -> Dict[str, float]:
        """各策略通关率"""
        rates = {}
        for name, results in self.results_by_strategy.items():
            if results:
                rates[name] = sum(1 for r in results if r.won) / len(results)
            else:
                rates[name] = 0.0
        return rates

    @property
    def avg_scores(self) -> Dict[str, float]:
        """各策略平均分"""
        avgs = {}
        for name, results in self.results_by_strategy.items():
            if results:
                avgs[name] = sum(r.final_score for r in results) / len(results)
            else:
                avgs[name] = 0.0
        return avgs

    @property
    def avg_moves_used(self) -> Dict[str, float]:
        """各策略平均使用步数（仅通关局）"""
        avgs = {}
        for name, results in self.results_by_strategy.items():
            won_results = [r for r in results if r.won]
            if won_results:
                avgs[name] = sum(r.moves_used for r in won_results) / len(won_results)
            else:
                avgs[name] = 0.0
        return avgs

    def summary(self) -> str:
        """生成人类可读的摘要"""
        lines = [f"=== 难度评估报告 (模拟 {self.n_simulations} 次) ==="]
        lines.append(f"棋盘: {self.level_config.get('board_width')}x{self.level_config.get('board_height')}")
        lines.append(f"颜色数: {self.level_config.get('num_colors')}")
        lines.append(f"步数限制: {self.level_config.get('max_moves')}")
        lines.append("")

        for name in self.results_by_strategy:
            rates = self.win_rates
            avgs = self.avg_scores
            moves = self.avg_moves_used
            lines.append(f"[{name}]")
            lines.append(f"  通关率: {rates.get(name, 0):.1%}")
            lines.append(f"  平均分: {avgs.get(name, 0):.0f}")
            lines.append(f"  通关平均步数: {moves.get(name, 0):.1f}")
            lines.append("")

        return "\n".join(lines)


# ==================== 模拟器 ====================

class MonteCarloSimulator:
    """
    Monte Carlo 关卡模拟器

    用多种策略的 AI 玩家模拟大量游戏，统计关卡表现。
    这是关卡设计验证的核心工具。
    """

    def __init__(self, rule: GameRule):
        self.rule = rule
        self.strategies = {
            "random": RandomPlayer(),
            "greedy": GreedyPlayer(),
            "heuristic": HeuristicPlayer(),
        }

    def simulate_one(self, level_config: dict, strategy: PlayerStrategy,
                     rng: np.random.Generator) -> SimulationResult:
        """模拟一局游戏"""
        state = self.rule.create_initial_state(level_config, rng=rng)
        moves_used = 0
        max_chain = 0
        initial_moves = state.moves_left

        while not state.is_over:
            valid_moves = self.rule.get_valid_moves(state)
            if not valid_moves:
                # 死局：洗牌（最多尝试3次）
                shuffled = False
                for _ in range(3):
                    if hasattr(self.rule, 'shuffle_board'):
                        state = self.rule.shuffle_board(state, rng=rng)
                        valid_moves = self.rule.get_valid_moves(state)
                        if valid_moves:
                            shuffled = True
                            break
                if not shuffled:
                    state.is_over = True
                    break

            move = strategy.choose_move(state, valid_moves, self.rule, rng)
            old_score = state.score
            state = self.rule.apply_move(state, move, rng=rng)
            moves_used += 1

        return SimulationResult(
            won=state.is_won,
            final_score=state.score,
            moves_used=moves_used,
        )

    def evaluate(self, level_config: dict, n_simulations: int = 500,
                 strategies: Optional[List[str]] = None) -> DifficultyReport:
        """
        对关卡进行全面评估

        Args:
            level_config: 关卡配置字典
            n_simulations: 每种策略模拟次数
            strategies: 要使用的策略名列表，默认全部

        Returns:
            DifficultyReport 包含详细统计
        """
        if strategies is None:
            strategies = list(self.strategies.keys())

        report = DifficultyReport(
            level_config=level_config,
            n_simulations=n_simulations,
        )

        for strategy_name in strategies:
            strategy = self.strategies[strategy_name]
            results = []

            for i in range(n_simulations):
                # 每次模拟用不同的随机种子
                seed = level_config.get("seed", 0)
                rng = np.random.default_rng(seed * 10000 + i)
                result = self.simulate_one(level_config, strategy, rng)
                results.append(result)

            report.results_by_strategy[strategy_name] = results

        return report
