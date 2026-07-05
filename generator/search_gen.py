"""
搜索式关卡生成器 — 爬山法/遗传算法优化关卡参数

核心思路:
1. 从随机关卡开始
2. 用 simulator 评估当前难度
3. 微调参数（步数±1, 颜色数±1, 目标分±500等）
4. 保留使难度更接近目标的修改
5. 重复直到收敛

比 random_gen 更高效：不是盲目随机再过滤，而是定向搜索。
"""

import numpy as np
from typing import Optional, List, Tuple
from level.schema import LevelConfig, ObjectiveConfig
from engine.match3 import Match3Rule
from solver.simulator import MonteCarloSimulator
from solver.difficulty import compute_difficulty


class HillClimbGenerator:
    """
    爬山法关卡生成器

    通过逐步微调关卡参数，使难度逼近目标值。
    """

    def __init__(self, rule: Optional[Match3Rule] = None):
        self.rule = rule or Match3Rule()
        self.simulator = MonteCarloSimulator(self.rule)

    def generate(self, target_difficulty: float,
                 constraints: Optional[dict] = None,
                 max_iterations: int = 50,
                 n_simulations: int = 200) -> Tuple[LevelConfig, float]:
        """
        生成一个接近目标难度的关卡

        Args:
            target_difficulty: 目标难度 0.0~1.0
            constraints: 固定约束 (如固定棋盘大小)
            max_iterations: 最大迭代次数
            n_simulations: 每次评估的模拟次数

        Returns:
            (关卡配置, 实际难度分数)
        """
        rng = np.random.default_rng()
        c = constraints or {}

        # 初始化关卡参数
        config = LevelConfig(
            board_width=c.get("board_width", 7),
            board_height=c.get("board_height", 7),
            num_colors=c.get("num_colors", 5),
            max_moves=c.get("max_moves", 20),
            objectives=[ObjectiveConfig(type="score", target=c.get("target_score", 3000))],
            seed=int(rng.integers(0, 100000)),
        )

        # 评估初始难度
        current_diff = self._evaluate(config, n_simulations)
        best_config = config
        best_error = abs(current_diff - target_difficulty)

        print(f"  初始难度: {current_diff:.3f} (目标: {target_difficulty:.3f})")

        for iteration in range(max_iterations):
            # 生成邻居（微调参数）
            neighbor = self._mutate(config, current_diff, target_difficulty, rng, constraints)
            neighbor_diff = self._evaluate(neighbor, n_simulations)
            neighbor_error = abs(neighbor_diff - target_difficulty)

            if neighbor_error < best_error:
                best_config = neighbor
                best_error = neighbor_error
                config = neighbor
                current_diff = neighbor_diff
                print(f"  迭代 {iteration+1}: 难度 {current_diff:.3f} "
                      f"(误差 {best_error:.3f})")

            # 早停
            if best_error < 0.05:
                print(f"  收敛！误差 < 0.05")
                break

        return best_config, current_diff

    def generate_curve(self, difficulties: List[float],
                       constraints: Optional[dict] = None,
                       n_simulations: int = 200) -> List[Tuple[LevelConfig, float]]:
        """
        生成一组按难度排列的关卡（难度曲线）

        Args:
            difficulties: 难度序列，如 [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
            constraints: 固定约束

        Returns:
            [(关卡配置, 实际难度), ...]
        """
        results = []
        for i, target in enumerate(difficulties):
            print(f"\n生成关卡 {i+1}/{len(difficulties)} (目标难度: {target:.2f})")
            config, actual_diff = self.generate(
                target_difficulty=target,
                constraints=constraints,
                n_simulations=n_simulations,
            )
            results.append((config, actual_diff))
        return results

    def _evaluate(self, config: LevelConfig, n_simulations: int) -> float:
        """评估关卡难度"""
        report = self.simulator.evaluate(
            config.to_dict(),
            n_simulations=n_simulations,
            strategies=["random", "greedy"],
        )
        return compute_difficulty(report)

    def _mutate(self, config: LevelConfig, current_diff: float, target_diff: float,
                rng: np.random.Generator, constraints: Optional[dict] = None) -> LevelConfig:
        """
        微调关卡参数

        如果当前太简单 → 减少步数/增加颜色/提高目标
        如果当前太难 → 增加步数/减少颜色/降低目标
        """
        c = constraints or {}
        new_config = LevelConfig(
            board_width=config.board_width,
            board_height=config.board_height,
            num_colors=config.num_colors,
            max_moves=config.max_moves,
            objectives=[ObjectiveConfig(type=o.type, target=o.target, color=o.color)
                       for o in config.objectives],
            obstacles=config.obstacles[:],
            seed=int(rng.integers(0, 100000)),
        )

        # 需要变难还是变简单
        need_harder = current_diff < target_diff

        # 随机选一个维度修改
        dimension = rng.integers(0, 3)

        if dimension == 0 and "max_moves" not in c:
            # 调整步数
            delta = -2 if need_harder else 2
            new_config.max_moves = max(5, min(50, new_config.max_moves + delta))

        elif dimension == 1 and "num_colors" not in c:
            # 调整颜色数
            delta = 1 if need_harder else -1
            new_config.num_colors = max(3, min(8, new_config.num_colors + delta))

        elif dimension == 2:
            # 调整目标分数
            if new_config.objectives:
                factor = 1.2 if need_harder else 0.8
                new_config.objectives[0].target = int(new_config.objectives[0].target * factor)

        return new_config
