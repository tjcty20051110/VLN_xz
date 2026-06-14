import json
from collections import deque

with open('urdf/maze_layout.json') as f:
    data = json.load(f)

maze = data['layout']
start = tuple(data['start'])
goal = tuple(data['goal'])

queue = deque([start])
visited = {start}
path_found = False

while queue:
    y, x = queue.popleft()
    if (y, x) == goal:
        path_found = True
        break
    for dy, dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        ny, nx = y+dy, x+dx
        if 0 <= ny < 10 and 0 <= nx < 10 and (ny,nx) not in visited and maze[ny][nx] == 0:
            visited.add((ny,nx))
            queue.append((ny,nx))

print('Path exists:', path_found)
print('Visited cells:', len(visited))

for row in maze:
    print(''.join(['#' if c==1 else ' ' for c in row]))
