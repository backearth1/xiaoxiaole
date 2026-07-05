"""
消消乐关卡设计验证与生成 CLI 工具

用法:
  python cli.py evaluate level/examples/level_easy.json
  python cli.py generate --difficulty 0.5 --count 3
  python cli.py generate-curve --levels 10
  python cli.py simulate level/examples/level_easy.json --runs 1000
"""

import argparse
import sys
import json
import time
from pathlib import Path

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent))

from engine.match3 import Match3Rule
from level.schema import LevelConfig
from solver.simulator import MonteCarloSimulator
from solver.difficulty import compute_difficulty, difficulty_label, print_difficulty_report
from generator.random_gen import RandomGenerator
from generator.search_gen import HillClimbGenerator


def cmd_evaluate(args):
    """评估一个关卡的难度"""
    config = LevelConfig.load(args.level_file)
    rule = Match3Rule(num_colors=config.num_colors)
    simulator = MonteCarloSimulator(rule)

    print(f"正在评估关卡: {args.level_file}")
    print(f"模拟次数: {args.runs}")
    print()

    start = time.time()
    report = simulator.evaluate(config.to_dict(), n_simulations=args.runs)
    elapsed = time.time() - start

    print_difficulty_report(report)
    print(f"\n耗时: {elapsed:.1f}s")


def cmd_simulate(args):
    """运行一次模拟，展示游戏过程"""
    import numpy as np

    config = LevelConfig.load(args.level_file)
    rule = Match3Rule(num_colors=config.num_colors)

    rng = np.random.default_rng(args.seed)
    state = rule.create_initial_state(config.to_dict(), rng=rng)

    print(f"=== 模拟游戏: {args.level_file} ===")
    print(f"目标: {config.objectives[0].type} = {config.objectives[0].target}")
    print(f"步数限制: {config.max_moves}")
    print()

    step = 0
    while not state.is_over:
        valid_moves = rule.get_valid_moves(state)
        if not valid_moves:
            print("无合法移动，游戏结束")
            state.is_over = True
            break

        # 使用贪心策略
        best_move = valid_moves[0]
        best_score = -1
        for move in valid_moves:
            sim_state = rule.apply_move(state, move, rng=np.random.default_rng(42))
            if sim_state.score - state.score > best_score:
                best_score = sim_state.score - state.score
                best_move = move

        state = rule.apply_move(state, best_move, rng=rng)
        step += 1

        if args.verbose:
            print(f"步骤 {step}: {best_move} → 得分 +{best_score}, 总分 {state.score}, "
                  f"剩余 {state.moves_left} 步")

    print()
    print(f"结果: {'通关!' if state.is_won else '未通关'}")
    print(f"最终得分: {state.score}")
    print(f"使用步数: {step}")


def cmd_generate(args):
    """生成关卡"""
    rule = Match3Rule()

    if args.method == "random":
        gen = RandomGenerator(rule)
        constraints = {}
        if args.width:
            constraints["board_width"] = args.width
        if args.height:
            constraints["board_height"] = args.height

        print(f"随机生成 {args.count} 个关卡 (目标难度: {args.difficulty})")
        levels = gen.generate_batch(
            count=args.count,
            target_difficulty=args.difficulty,
            n_simulations=args.runs,
            constraints=constraints if constraints else None,
        )
    else:
        gen = HillClimbGenerator(rule)
        constraints = {}
        if args.width:
            constraints["board_width"] = args.width
        if args.height:
            constraints["board_height"] = args.height

        print(f"搜索式生成 {args.count} 个关卡 (目标难度: {args.difficulty})")
        levels = []
        for i in range(args.count):
            print(f"\n--- 关卡 {i+1}/{args.count} ---")
            config, actual = gen.generate(
                target_difficulty=args.difficulty,
                constraints=constraints if constraints else None,
                n_simulations=args.runs,
            )
            levels.append(config)

    # 保存
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, level in enumerate(levels):
        path = output_dir / f"generated_level_{i+1}.json"
        level.save(str(path))
        print(f"  保存: {path}")


def cmd_generate_curve(args):
    """生成一组递增难度的关卡"""
    import numpy as np

    rule = Match3Rule()
    gen = HillClimbGenerator(rule)

    # 生成难度曲线
    difficulties = np.linspace(0.2, 0.8, args.levels).tolist()
    print(f"生成 {args.levels} 个关卡，难度从 0.2 到 0.8")
    print(f"难度序列: {[f'{d:.2f}' for d in difficulties]}")

    results = gen.generate_curve(difficulties, n_simulations=args.runs)

    # 保存
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, (config, actual_diff) in enumerate(results):
        path = output_dir / f"curve_level_{i+1:02d}_diff{actual_diff:.2f}.json"
        config.save(str(path))
        print(f"  关卡 {i+1}: 难度 {actual_diff:.3f} → {path}")


def main():
    parser = argparse.ArgumentParser(
        description="消消乐关卡设计验证与生成工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python cli.py evaluate level/examples/level_easy.json
  python cli.py evaluate level/examples/level_hard.json --runs 1000
  python cli.py simulate level/examples/level_easy.json --verbose
  python cli.py generate --difficulty 0.5 --count 3
  python cli.py generate --difficulty 0.7 --method search
  python cli.py generate-curve --levels 10
        """)

    subparsers = parser.add_subparsers(dest="command")

    # evaluate 子命令
    p_eval = subparsers.add_parser("evaluate", help="评估关卡难度")
    p_eval.add_argument("level_file", help="关卡 JSON 文件路径")
    p_eval.add_argument("--runs", type=int, default=500, help="模拟次数 (默认 500)")

    # simulate 子命令
    p_sim = subparsers.add_parser("simulate", help="模拟一局游戏")
    p_sim.add_argument("level_file", help="关卡 JSON 文件路径")
    p_sim.add_argument("--seed", type=int, default=42, help="随机种子")
    p_sim.add_argument("--verbose", "-v", action="store_true", help="显示每步详情")

    # generate 子命令
    p_gen = subparsers.add_parser("generate", help="生成关卡")
    p_gen.add_argument("--difficulty", type=float, default=0.5, help="目标难度 (0.0~1.0)")
    p_gen.add_argument("--count", type=int, default=3, help="生成数量")
    p_gen.add_argument("--method", choices=["random", "search"], default="search", help="生成方法")
    p_gen.add_argument("--runs", type=int, default=200, help="每关验证模拟次数")
    p_gen.add_argument("--width", type=int, default=None, help="固定棋盘宽度")
    p_gen.add_argument("--height", type=int, default=None, help="固定棋盘高度")
    p_gen.add_argument("--output", default="output/generated", help="输出目录")

    # generate-curve 子命令
    p_curve = subparsers.add_parser("generate-curve", help="生成难度曲线关卡集")
    p_curve.add_argument("--levels", type=int, default=10, help="关卡数量")
    p_curve.add_argument("--runs", type=int, default=200, help="每关验证模拟次数")
    p_curve.add_argument("--output", default="output/curve", help="输出目录")

    args = parser.parse_args()

    if args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "generate-curve":
        cmd_generate_curve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
