"""
抽象游戏规则接口 — 所有消除类游戏的统一接口。
扩展到其他消消乐类型时只需实现此接口。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Any
import numpy as np
import copy


@dataclass
class Move:
    """一次玩家操作"""
    row1: int
    col1: int
    row2: int
    col2: int

    def __repr__(self):
        return f"Move(({self.row1},{self.col1})->({self.row2},{self.col2}))"


@dataclass
class Objective:
    """关卡目标"""
    type: str  # "score", "collect", "clear_obstacle"
    target: int
    color: Optional[int] = None  # 仅 collect 类型使用


@dataclass
class GameState:
    """游戏运行状态"""
    board: np.ndarray
    score: int = 0
    moves_left: int = 0
    objectives: List[Objective] = field(default_factory=list)
    collected: dict = field(default_factory=dict)  # {color: count}
    is_over: bool = False
    is_won: bool = False
    # 下落收集相关
    drop_items: dict = field(default_factory=dict)  # {(row,col): item_id} 记录特殊物品位置
    drop_collected: int = 0  # 已到达底部的物品数量

    def clone(self) -> 'GameState':
        new_state = GameState(
            board=self.board.copy(),
            score=self.score,
            moves_left=self.moves_left,
            objectives=copy.deepcopy(self.objectives),
            collected=self.collected.copy(),
            is_over=self.is_over,
            is_won=self.is_won,
            drop_items=self.drop_items.copy(),
            drop_collected=self.drop_collected,
        )
        return new_state


class GameRule(ABC):
    """
    消除游戏的抽象接口。

    要迁移到新的消消乐类型（如 PopStar、连线消除），
    只需继承此类并实现以下方法。
    """

    @abstractmethod
    def get_valid_moves(self, state: GameState) -> List[Move]:
        """返回当前状态下所有合法操作"""
        pass

    @abstractmethod
    def apply_move(self, state: GameState, move: Move, rng: Optional[np.random.Generator] = None) -> GameState:
        """
        执行一次操作，返回新的游戏状态。
        包含：交换/点击 → 检测消除 → 执行消除 → 下落 → 补充 → 连锁检测
        rng: 随机数生成器，用于控制补充新 tile 的随机性
        """
        pass

    @abstractmethod
    def check_objectives(self, state: GameState) -> GameState:
        """检查目标完成情况，更新 is_won / is_over"""
        pass

    @abstractmethod
    def create_initial_state(self, level_config: dict, rng: Optional[np.random.Generator] = None) -> GameState:
        """根据关卡配置创建初始游戏状态"""
        pass
