"""
经典三消规则引擎 (Candy Crush 风格)

规则：
- 交换相邻两个 tile（上下左右）
- 行或列中3个及以上连续同色 → 消除
- 消除后上方 tile 下落，顶部补充随机新 tile
- 连锁：下落后再次检测消除，重复直到稳定
- 特殊消除：4连→条纹糖果(line clear), T/L形→包装糖果(area clear), 5连→颜色炸弹
"""

import numpy as np
from typing import List, Tuple, Optional, Set
from .base import GameRule, GameState, Move, Objective

# Tile 值约定：
# 0 = 空格
# 1~N = 普通颜色 (N=num_colors)
# -1 = 障碍物(不可移动不可消除)
# 100 = 沙子（连通整体，不参与消除匹配，向空位蔓延）

EMPTY = 0
OBSTACLE = -1
DROP_ITEM_BASE = 100  # 兼容旧接口
SAND = 100  # 沙子统一值


class Match3Rule(GameRule):
    """经典三消规则实现"""

    def __init__(self, num_colors: int = 5):
        self.num_colors = num_colors

    def get_valid_moves(self, state: GameState) -> List[Move]:
        """找到所有能产生消除的合法交换"""
        board = state.board
        rows, cols = board.shape
        valid = []

        for r in range(rows):
            for c in range(cols):
                if board[r, c] <= 0 or board[r, c] >= DROP_ITEM_BASE:
                    continue
                # 向右交换
                if c + 1 < cols and board[r, c + 1] > 0 and board[r, c + 1] < DROP_ITEM_BASE:
                    if self._swap_causes_match(board, r, c, r, c + 1):
                        valid.append(Move(r, c, r, c + 1))
                # 向下交换
                if r + 1 < rows and board[r + 1, c] > 0 and board[r + 1, c] < DROP_ITEM_BASE:
                    if self._swap_causes_match(board, r, c, r + 1, c):
                        valid.append(Move(r, c, r + 1, c))

        return valid

    def apply_move(self, state: GameState, move: Move, rng: Optional[np.random.Generator] = None) -> GameState:
        """执行一次交换操作，处理消除、下落、补充、连锁"""
        if rng is None:
            rng = np.random.default_rng()

        new_state = state.clone()
        board = new_state.board

        # 执行交换
        board[move.row1, move.col1], board[move.row2, move.col2] = \
            board[move.row2, move.col2], board[move.row1, move.col1]

        # 消除 → 沙子蔓延（或普通模式下落+补充）
        total_eliminated = 0
        chain_count = 0

        # 检查是否为沙子模式
        has_sand = np.any(board == SAND)

        if not hasattr(new_state, '_sand_movements'):
            new_state._sand_movements = []

        if has_sand:
            # 沙子模式：消除后空格永久保留，不下落不补充
            matches = self._find_all_matches(board)
            if matches:
                chain_count = 1
                eliminated = self._eliminate_matches(board, matches)
                total_eliminated = eliminated

                for r, c, color in matches:
                    if color > 0:
                        new_state.collected[color] = new_state.collected.get(color, 0) + 1

                # 沙子蔓延到所有连通空格
                sand_moves = self._flow_sand(board, new_state)
                if sand_moves:
                    new_state._sand_movements.extend(sand_moves)
        else:
            # 普通模式：下落+补充+连锁
            while True:
                matches = self._find_all_matches(board)
                if not matches:
                    break

                chain_count += 1
                eliminated = self._eliminate_matches(board, matches)
                total_eliminated += eliminated

                for r, c, color in matches:
                    if color > 0:
                        new_state.collected[color] = new_state.collected.get(color, 0) + 1

                self._apply_gravity(board)
                self._fill_empty(board, rng)

        # 计算得分（连锁加成）
        base_score = total_eliminated * 10
        chain_bonus = max(0, chain_count - 1) * 50
        new_state.score += base_score + chain_bonus
        new_state.moves_left -= 1

        # 检查目标
        new_state = self.check_objectives(new_state)

        return new_state

    def check_objectives(self, state: GameState) -> GameState:
        """检查胜利/失败条件"""
        all_met = True
        for obj in state.objectives:
            if obj.type == "score":
                if state.score < obj.target:
                    all_met = False
            elif obj.type == "collect":
                collected = state.collected.get(obj.color, 0)
                if collected < obj.target:
                    all_met = False
            elif obj.type == "drop":
                if state.drop_collected < obj.target:
                    all_met = False

        if all_met and state.objectives:
            state.is_won = True
            state.is_over = True
        elif state.moves_left <= 0:
            state.is_over = True
        elif not state.is_won and np.any(state.board == SAND):
            # 沙子模式额外失败检测：
            # 如果没有任何合法 move 能消除沙子边界附近的 tile，则无法赢，判定失败
            if not self._can_sand_still_grow(state):
                state.is_over = True

        return state

    def _can_sand_still_grow(self, state: GameState) -> bool:
        """
        检查沙子是否还有可能继续蔓延。

        条件：存在至少一个合法 move，消除后产生的空格与沙子（或与沙子连通的空格链）相邻。
        """
        board = state.board
        rows, cols = board.shape

        # 1. 找到沙子的"可达边界"：从沙子出发，经过空格可达的所有位置的相邻 tile 位置
        from collections import deque
        sand_region = set()  # 沙子 + 与沙子连通的空格
        for r in range(rows):
            for c in range(cols):
                if board[r, c] == SAND:
                    sand_region.add((r, c))

        # BFS 扩展连通的空格
        queue = deque(list(sand_region))
        while queue:
            r, c = queue.popleft()
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and
                        (nr, nc) not in sand_region and board[nr, nc] == EMPTY):
                    sand_region.add((nr, nc))
                    queue.append((nr, nc))

        # 2. 找到沙子区域边界相邻的所有 tile 位置（这些 tile 如果被消除，沙子就能蔓延）
        border_tiles = set()
        for r, c in sand_region:
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and
                        (nr, nc) not in sand_region and board[nr, nc] > 0):
                    border_tiles.add((nr, nc))

        if not border_tiles:
            return False  # 沙子周围没有任何 tile 了

        # 3. 检查是否有合法 move 能消除 border_tiles 中的任何一个
        valid_moves = self.get_valid_moves(state)
        for move in valid_moves:
            # 模拟交换
            board[move.row1, move.col1], board[move.row2, move.col2] = \
                board[move.row2, move.col2], board[move.row1, move.col1]

            matches = self._find_all_matches(board)
            match_positions = {(r, c) for r, c, _ in matches}

            # 换回
            board[move.row1, move.col1], board[move.row2, move.col2] = \
                board[move.row2, move.col2], board[move.row1, move.col1]

            # 检查消除的位置是否有任何一个在沙子边界上
            if match_positions & border_tiles:
                return True  # 这个 move 可以让沙子蔓延

        return False  # 没有任何 move 能让沙子蔓延

    def create_initial_state(self, level_config: dict, rng: Optional[np.random.Generator] = None) -> GameState:
        """根据关卡配置创建初始棋盘"""
        if rng is None:
            rng = np.random.default_rng()

        width = level_config.get("board_width", 7)
        height = level_config.get("board_height", 7)
        num_colors = level_config.get("num_colors", self.num_colors)
        max_moves = level_config.get("max_moves", 25)

        # 解析目标
        objectives = []
        for obj_data in level_config.get("objectives", [{"type": "score", "target": 1000}]):
            objectives.append(Objective(
                type=obj_data["type"],
                target=obj_data["target"],
                color=obj_data.get("color"),
            ))

        # 生成初始棋盘（保证无初始匹配）
        if level_config.get("initial_board") is not None:
            board = np.array(level_config["initial_board"], dtype=np.int32)
        else:
            board = self._generate_no_match_board(height, width, num_colors, rng)

        # 放置障碍物
        for obstacle in level_config.get("obstacles", []):
            for pos in obstacle.get("positions", []):
                board[pos[0], pos[1]] = OBSTACLE

        # 放置沙子（统一值 SAND）
        drop_items = {}
        for i, pos in enumerate(level_config.get("drop_items", [])):
            r, c = pos[0], pos[1]
            board[r, c] = SAND
            drop_items[(r, c)] = SAND

        state = GameState(
            board=board,
            score=0,
            moves_left=max_moves,
            objectives=objectives,
            drop_items=drop_items,
        )

        return state

    def shuffle_board(self, state: GameState, rng: Optional[np.random.Generator] = None) -> GameState:
        """
        洗牌：当没有合法移动时，重新打乱棋盘（保留障碍物位置）。
        真实游戏中遇到死局会自动洗牌。
        """
        if rng is None:
            rng = np.random.default_rng()

        new_state = state.clone()
        board = new_state.board
        rows, cols = board.shape

        # 收集所有非障碍物的位置和颜色
        positions = []
        colors = []
        for r in range(rows):
            for c in range(cols):
                if board[r, c] > 0:
                    positions.append((r, c))
                    colors.append(board[r, c])

        # 打乱颜色
        rng.shuffle(colors)

        # 放回去
        for (r, c), color in zip(positions, colors):
            board[r, c] = color

        # 消除初始匹配
        while True:
            matches = self._find_all_matches(board)
            if not matches:
                break
            self._eliminate_matches(board, matches)
            self._apply_gravity(board)
            self._fill_empty(board, rng)

        return new_state

    # ==================== 内部方法 ====================

    def _has_sand_adjacent_empty(self, board: np.ndarray) -> bool:
        """检查是否有空格与沙子相邻（即沙子还能继续蔓延）"""
        rows, cols = board.shape
        for r in range(rows):
            for c in range(cols):
                if board[r, c] == SAND:
                    for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and board[nr, nc] == EMPTY:
                            return True
        return False

    def _flow_sand(self, board: np.ndarray, state: GameState):
        """
        沙子 BFS 蔓延算法。

        沙子是一个连通整体。每次消除后，沙子向所有与自身连通的空格蔓延，
        直到没有更多可达的空格为止。
        沙子只增不减，始终保持连通。任意沙子格子触碰底行即通关。

        Returns:
            list of dict: [{'to': [r,c], 'collected': bool}, ...] 新蔓延的格子
        """
        from collections import deque

        rows, cols = board.shape
        bottom_row = rows - 1
        movements = []

        # 找到当前所有沙子格子
        sand_cells = set()
        for r in range(rows):
            for c in range(cols):
                if board[r, c] == SAND:
                    sand_cells.add((r, c))

        if not sand_cells:
            return movements

        # BFS：从所有沙子边缘出发，持续扩展到所有连通的空格
        queue = deque()
        visited = set(sand_cells)

        # 初始化队列：沙子边缘相邻的空格
        for sr, sc in sand_cells:
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = sr + dr, sc + dc
                if (0 <= nr < rows and 0 <= nc < cols and
                        (nr, nc) not in visited and board[nr, nc] == EMPTY):
                    queue.append((nr, nc))
                    visited.add((nr, nc))

        # BFS 持续扩展：每个新占据的格子又会带来新的相邻空格
        while queue:
            r, c = queue.popleft()
            board[r, c] = SAND
            sand_cells.add((r, c))
            movements.append({
                'to': [r, c],
                'collected': False,
            })

            # 这个新沙子格子可能又有相邻空格
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and
                        (nr, nc) not in visited and board[nr, nc] == EMPTY):
                    queue.append((nr, nc))
                    visited.add((nr, nc))

        # 检查是否触碰底部
        reached_bottom = False
        for c in range(cols):
            if board[bottom_row, c] == SAND:
                reached_bottom = True
                break

        if reached_bottom:
            # 通关：设置收集目标达成
            for obj in state.objectives:
                if obj.type == "drop":
                    state.drop_collected = obj.target
            # 标记收集
            for m in movements:
                if m['to'][0] == bottom_row:
                    m['collected'] = True

        return movements

    def _swap_causes_match(self, board: np.ndarray, r1: int, c1: int, r2: int, c2: int) -> bool:
        """检查交换后是否会产生3连"""
        # 临时交换
        board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
        has_match = (
            self._check_match_at(board, r1, c1) or
            self._check_match_at(board, r2, c2)
        )
        # 换回
        board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
        return has_match

    def _check_match_at(self, board: np.ndarray, row: int, col: int) -> bool:
        """检查某个位置是否参与了3连"""
        color = board[row, col]
        if color <= 0 or color >= DROP_ITEM_BASE:
            return False

        rows, cols = board.shape

        # 水平检查
        h_count = 1
        # 向左
        c = col - 1
        while c >= 0 and board[row, c] == color:
            h_count += 1
            c -= 1
        # 向右
        c = col + 1
        while c < cols and board[row, c] == color:
            h_count += 1
            c += 1

        if h_count >= 3:
            return True

        # 垂直检查
        v_count = 1
        # 向上
        r = row - 1
        while r >= 0 and board[r, col] == color:
            v_count += 1
            r -= 1
        # 向下
        r = row + 1
        while r < rows and board[r, col] == color:
            v_count += 1
            r += 1

        return v_count >= 3

    def _find_all_matches(self, board: np.ndarray) -> List[Tuple[int, int, int]]:
        """找到所有匹配的位置，返回 [(row, col, color), ...]"""
        rows, cols = board.shape
        matched: Set[Tuple[int, int, int]] = set()

        # 水平扫描
        for r in range(rows):
            c = 0
            while c < cols:
                color = board[r, c]
                if color <= 0 or color >= DROP_ITEM_BASE:
                    c += 1
                    continue
                # 找连续同色
                end = c + 1
                while end < cols and board[r, end] == color:
                    end += 1
                if end - c >= 3:
                    for cc in range(c, end):
                        matched.add((r, cc, color))
                c = end

        # 垂直扫描
        for c in range(cols):
            r = 0
            while r < rows:
                color = board[r, c]
                if color <= 0 or color >= DROP_ITEM_BASE:
                    r += 1
                    continue
                end = r + 1
                while end < rows and board[end, c] == color:
                    end += 1
                if end - r >= 3:
                    for rr in range(r, end):
                        matched.add((rr, c, color))
                r = end

        return list(matched)

    def _eliminate_matches(self, board: np.ndarray, matches: List[Tuple[int, int, int]]) -> int:
        """消除匹配的 tile，返回消除数量"""
        count = 0
        for r, c, _ in matches:
            if board[r, c] > 0:
                board[r, c] = EMPTY
                count += 1
        return count

    def _apply_gravity(self, board: np.ndarray):
        """
        让普通 tile 下落填充空位。
        沙子 (>=DROP_ITEM_BASE) 和障碍物 (OBSTACLE) 保持原位不动。
        普通 tile 下落时跳过被沙子/障碍物占据的行。
        """
        rows, cols = board.shape
        for c in range(cols):
            # 收集本列所有"固定物"位置（沙子和障碍物）
            fixed = set()
            for r in range(rows):
                if board[r, c] == OBSTACLE or board[r, c] >= DROP_ITEM_BASE:
                    fixed.add(r)

            # 收集本列所有普通 tile（从下到上的顺序）
            tiles = []
            for r in range(rows - 1, -1, -1):
                if r not in fixed and board[r, c] > 0:
                    tiles.append(board[r, c])
                    board[r, c] = EMPTY

            # 从底部开始放回，跳过固定位置
            write_idx = 0
            for r in range(rows - 1, -1, -1):
                if r in fixed:
                    continue
                if write_idx < len(tiles):
                    board[r, c] = tiles[write_idx]
                    write_idx += 1
                else:
                    board[r, c] = EMPTY

    def _fill_empty(self, board: np.ndarray, rng: np.random.Generator):
        """从顶部补充新的随机 tile"""
        rows, cols = board.shape
        for c in range(cols):
            for r in range(rows):
                if board[r, c] == EMPTY:
                    board[r, c] = rng.integers(1, self.num_colors + 1)

    def _generate_no_match_board(self, rows: int, cols: int, num_colors: int,
                                  rng: np.random.Generator) -> np.ndarray:
        """生成一个没有初始匹配的棋盘"""
        board = np.zeros((rows, cols), dtype=np.int32)

        for r in range(rows):
            for c in range(cols):
                available = list(range(1, num_colors + 1))

                # 排除会造成水平3连的颜色
                if c >= 2 and board[r, c - 1] == board[r, c - 2] and board[r, c - 1] > 0:
                    color_to_avoid = board[r, c - 1]
                    if color_to_avoid in available:
                        available.remove(color_to_avoid)

                # 排除会造成垂直3连的颜色
                if r >= 2 and board[r - 1, c] == board[r - 2, c] and board[r - 1, c] > 0:
                    color_to_avoid = board[r - 1, c]
                    if color_to_avoid in available:
                        available.remove(color_to_avoid)

                board[r, c] = rng.choice(available)

        return board
