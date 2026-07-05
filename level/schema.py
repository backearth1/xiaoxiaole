"""
关卡数据格式定义和加载/保存工具
"""

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from pathlib import Path


@dataclass
class ObstacleConfig:
    """障碍物配置"""
    type: str  # "ice", "stone", "chain"
    positions: List[List[int]] = field(default_factory=list)


@dataclass
class ObjectiveConfig:
    """关卡目标配置"""
    type: str  # "score", "collect", "clear_obstacle"
    target: int
    color: Optional[int] = None


@dataclass
class LevelConfig:
    """关卡配置"""
    board_width: int = 7
    board_height: int = 7
    num_colors: int = 5
    max_moves: int = 25
    objectives: List[ObjectiveConfig] = field(default_factory=lambda: [ObjectiveConfig("score", 1000)])
    obstacles: List[ObstacleConfig] = field(default_factory=list)
    initial_board: Optional[List[List[int]]] = None
    seed: Optional[int] = None

    def to_dict(self) -> dict:
        """转换为字典，可序列化为 JSON"""
        d = {
            "board_width": self.board_width,
            "board_height": self.board_height,
            "num_colors": self.num_colors,
            "max_moves": self.max_moves,
            "objectives": [{"type": o.type, "target": o.target, "color": o.color} for o in self.objectives],
            "obstacles": [{"type": o.type, "positions": o.positions} for o in self.obstacles],
            "initial_board": self.initial_board,
            "seed": self.seed,
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'LevelConfig':
        """从字典加载"""
        objectives = [ObjectiveConfig(**o) for o in d.get("objectives", [{"type": "score", "target": 1000}])]
        obstacles = [ObstacleConfig(**o) for o in d.get("obstacles", [])]
        return cls(
            board_width=d.get("board_width", 7),
            board_height=d.get("board_height", 7),
            num_colors=d.get("num_colors", 5),
            max_moves=d.get("max_moves", 25),
            objectives=objectives,
            obstacles=obstacles,
            initial_board=d.get("initial_board"),
            seed=d.get("seed"),
        )

    def save(self, path: str):
        """保存关卡到 JSON 文件"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'LevelConfig':
        """从 JSON 文件加载关卡"""
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))
