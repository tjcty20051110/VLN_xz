"""
生成 10x10 有通路的迷宫
使用递归回溯算法（适配偶数尺寸）
"""
import json
import random

random.seed(42)

size = 10

# 初始化：外围是墙，内部全为通道
# 然后在内部随机放置一些墙形成迷宫
maze = [[1 for _ in range(size)] for _ in range(size)]

# 先打通所有内部格子
for y in range(1, size - 1):
    for x in range(1, size - 1):
        maze[y][x] = 0

# 使用递归回溯在内部生成迷宫
# 将内部视为 (size-2) x (size-2) 的网格
inner_size = size - 2

# 记录访问状态
visited = [[False for _ in range(inner_size)] for _ in range(inner_size)]

def carve(ix, iy):
    visited[iy][ix] = True
    directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    random.shuffle(directions)
    
    for dx, dy in directions:
        nx, ny = ix + dx, iy + dy
        if 0 <= nx < inner_size and 0 <= ny < inner_size and not visited[ny][nx]:
            # 在原始迷宫中放置墙来分隔
            # 内部坐标 (ix, iy) 对应原始坐标 (ix+1, iy+1)
            wall_x = (ix + 1) + dx
            wall_y = (iy + 1) + dy
            maze[wall_y][wall_x] = 1
            carve(nx, ny)

# 从左上角开始生成
carve(0, 0)

# 确保起点和终点是通道
start = [1, 1]
goal = [size - 2, size - 2]
maze[start[0]][start[1]] = 0
maze[goal[0]][goal[1]] = 0

# 确保起点和终点周围有通路
# 起点右侧和下方必须是通道
maze[start[0]][start[1] + 1] = 0
maze[start[0] + 1][start[1]] = 0
# 终点左侧和上方必须是通道
maze[goal[0]][goal[1] - 1] = 0
maze[goal[0] - 1][goal[1]] = 0

# BFS 验证通路
from collections import deque

def ensure_path(maze, start, goal):
    size = len(maze)
    queue = deque([(start[1], start[0])])
    visited = {(start[1], start[0])}
    
    while queue:
        x, y = queue.popleft()
        if (x, y) == (goal[1], goal[0]):
            return True
        
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in visited and maze[ny][nx] == 0:
                visited.add((nx, ny))
                queue.append((nx, ny))
    
    return False

if not ensure_path(maze, start, goal):
    print("No path! Using simple maze...")
    # 回退到简单迷宫
    maze = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 1, 1, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]

# 计算 cell_size
maze_size = 4.0
cell_size = maze_size / size

# 创建数据
data = {
    "grid_size": size,
    "cell_size": cell_size,
    "maze_size": maze_size,
    "wall_height": 0.3,
    "start": start,
    "goal": goal,
    "layout": maze
}

# 保存 JSON
with open('urdf/maze_layout.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2)

print(f"Generated {size}x{size} maze")
print(f"Start: {start}, Goal: {goal}")
print(f"Cell size: {cell_size:.4f}")
print(f"Path exists: {ensure_path(maze, start, goal)}")

# 打印迷宫
for row in maze:
    print(''.join(['#' if cell == 1 else ' ' for cell in row]))
