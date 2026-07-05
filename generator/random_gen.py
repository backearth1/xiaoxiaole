"""
随机关卡生成器 — 基于约束的随机生成 + 验证过滤

策略: 随机生成参数 → 模拟验证 → 过滤不合格的 → 返回通过验证的关卡
"""

import numpy as np
from typing import List, Optional
from level.schema import LevelConfig, ObjectiveConfig, ObstacleConfig
from engine.match3 import Match3Rule
from solver.simulator import MonteCarloSimulator
from solver.difficulty import compute_difficulty


class RandomGenerator:
    """
    随机关卡生成器

    生成随机参数的关卡，用模拟器验证后保留合格的。
    适合快速生成大量候选关卡。
    """

    def __init__(self, rule: Optional[Match3Rule] = None):
        self.rule = rule or Match3Rule()
        self.simulator = MonteCarloSimulator(self.rule)

    def generate_random_config(self, rng: np.random.Generator,
                                constraints: Optional[dict] = None) -> LevelConfig:
        """生成一个随机关卡配置"""
        c = constraints or {}

        board_width = c.get("board_width", rng.integers(5, 10))
        board_height = c.get("board_height", rng.integers(5, 10))
        num_colors = c.get("num_colors", rng.integers(4, 7))
        max_moves = c.get("max_moves", rng.integers(10, 35))

        # 目标分数与棋盘大小和步数相关
        base_score = board_width * board_height * max_moves * rng.integers(2, 6)
        objectives = [ObjectiveConfig(type="score", target=int(base_score))]

        # 随机障碍物（30%概率添加）
        obstacles = []
        if rng.random() < 0.3:
            n_obstacles = rng.integers(1, min(5, board_width * board_height // 10) + 1)
            positions = []
            for _ in range(n_obstacles):
                r = int(rng.integers(0, board_height))
                col = int(rng.integers(0, board_width))
                positions.append([r, col])
            obstacles.append(ObstacleConfig(type="ice", positions=positions))

        return LevelConfig(
            board_width=int(board_width),
            board_height=int(board_height),
            num_colors=int(num_colors),
            max_moves=int(max_moves),
            objectives=objectives,
            obstacles=obstacles,
            seed=int(rng.integers(0, 100000)),
        )

    def generate_batch(self, count: int, target_difficulty: Optional[float] = None,
                       tolerance: float = 0.15, max_attempts: int = 100,
                       n_simulations: int = 200,
                       constraints: Optional[dict] = None) -> List[LevelConfig]:
        """
        批量生成满足难度要求的关卡

        Args:
            count: 需要生成的关卡数
            target_difficulty: 目标难度 (0.0~1.0)，None 则不过滤
            tolerance: 难度容差
            max_attempts: 最大尝试次数
            n_simulations: 每关验证的模拟次数
            constraints: 固定参数约束

        Returns:
            满足要求的关卡列表
        """
        results = []
        rng = np.random.default_rng()
        attempts = 0

        while len(results) < count and attempts < max_attempts:
            attempts += 1
            config = self.generate_random_config(rng, constraints)

            if target_difficulty is not None:
                # 用模拟器评估难度
                report = self.simulator.evaluate(
                    config.to_dict(),
                    n_simulations=n_simulations,
                    strategies=["random", "greedy"],
                )
                difficulty = compute_difficulty(report)

                if abs(difficulty - target_difficulty) <= tolerance:
                    results.append(config)
                    print(f"  [✓] 关卡 {len(results)}/{count} 生成成功 "
                          f"(难度={difficulty:.3f}, 目标={target_difficulty:.3f})")
            else:
                results.append(config)

        if len(results) < count:
            print(f"  [!] 仅生成了 {len(results)}/{count} 个关卡 "
                  f"(尝试了 {attempts} 次)")

        return results
