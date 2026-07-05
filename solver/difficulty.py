"""
难度评估模块 — 将模拟结果转化为统一的难度分数

难度分数范围: 0.0 (极简单) ~ 1.0 (极难)

评估维度:
1. 通关率: 贪心玩家通关率越低 → 越难
2. 步数紧迫度: 通关时平均使用步数占总步数比例越高 → 越难
3. 策略差距: 贪心与随机的通关率差距大 → 需要更多策略思考
"""

from solver.simulator import DifficultyReport


def compute_difficulty(report: DifficultyReport) -> float:
    """
    综合评估难度，返回 0.0~1.0 的分数。

    计算方法:
    - 基础难度 = 1 - 贪心玩家通关率 (权重 0.5)
    - 步数紧迫度 = 通关平均步数 / 总步数 (权重 0.3)
    - 策略需求 = (贪心通关率 - 随机通关率) / max(贪心通关率, 0.01) (权重 0.2)
    """
    win_rates = report.win_rates
    avg_moves = report.avg_moves_used
    max_moves = report.level_config.get("max_moves", 25)

    # 维度1: 基础难度（贪心玩家通关率反转）
    greedy_win_rate = win_rates.get("greedy", 0.5)
    base_difficulty = 1.0 - greedy_win_rate

    # 维度2: 步数紧迫度
    greedy_avg_moves = avg_moves.get("greedy", max_moves * 0.5)
    if greedy_avg_moves > 0:
        move_pressure = min(1.0, greedy_avg_moves / max_moves)
    else:
        move_pressure = 0.5  # 无通关数据时默认中等

    # 维度3: 策略需求（贪心比随机好多少 → 需要策略）
    random_win_rate = win_rates.get("random", 0.0)
    if greedy_win_rate > 0.01:
        strategy_gap = (greedy_win_rate - random_win_rate) / greedy_win_rate
    else:
        strategy_gap = 1.0  # 贪心也过不了 → 极难

    # 加权综合
    difficulty = (
        0.5 * base_difficulty +
        0.3 * move_pressure +
        0.2 * min(1.0, strategy_gap)
    )

    return max(0.0, min(1.0, difficulty))


def difficulty_label(score: float) -> str:
    """将难度分数转为标签"""
    if score < 0.2:
        return "极简单"
    elif score < 0.4:
        return "简单"
    elif score < 0.6:
        return "中等"
    elif score < 0.8:
        return "困难"
    else:
        return "极难"


def print_difficulty_report(report: DifficultyReport):
    """打印完整的难度评估报告"""
    print(report.summary())
    score = compute_difficulty(report)
    label = difficulty_label(score)
    print(f"综合难度分数: {score:.3f} ({label})")
    print()

    # 设计建议
    win_rates = report.win_rates
    greedy_rate = win_rates.get("greedy", 0)

    if greedy_rate > 0.9:
        print("建议: 关卡太简单。可以减少步数、增加颜色数、或提高目标分数。")
    elif greedy_rate < 0.1:
        print("建议: 关卡太难。可以增加步数、减少颜色数、或降低目标分数。")
    elif greedy_rate < 0.3:
        print("建议: 关卡偏难，适合高级玩家。考虑是否需要降低难度。")
    else:
        print("建议: 难度适中，关卡设计合理。")
