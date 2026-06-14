"""
根据 maze_layout.json 和 waypoints.json 生成 maze.urdf
优先使用 maze_layout.json 中的 waypoints，回退到 waypoints.json
"""
import json
import os

with open('urdf/maze_layout.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 优先从 maze_layout.json 读 waypoints，回退到 waypoints.json
if 'waypoints' in data and data['waypoints']:
    wp_data = {'waypoints': data['waypoints']}
    print("Using waypoints from maze_layout.json")
else:
    with open('urdf/waypoints.json', 'r', encoding='utf-8') as f:
        wp_data = json.load(f)
    print("Using waypoints from waypoints.json (fallback)")

grid_size = data['grid_size']
cell_size = data['cell_size']
layout = data['layout']
wall_height = data['wall_height']

offset = (grid_size * cell_size) / 2 - cell_size / 2

urdf_lines = [
    '<?xml version="1.0"?>',
    '<robot name="maze">',
    '',
    '  <material name="ground_grey">',
    '    <color rgba="0.8 0.8 0.8 1.0"/>',
    '  </material>',
    '  <material name="wall_brown">',
    '    <color rgba="0.4 0.3 0.2 1.0"/>',
    '  </material>',
    '  <material name="start_green">',
    '    <color rgba="0.0 1.0 0.0 0.8"/>',
    '  </material>',
    '  <material name="goal_red">',
    '    <color rgba="1.0 0.0 0.0 0.8"/>',
    '  </material>',
    '  <material name="waypoint_blue">',
    '    <color rgba="0.0 0.0 1.0 0.8"/>',
    '  </material>',
    '  <material name="waypoint_orange">',
    '    <color rgba="1.0 0.5 0.0 0.8"/>',
    '  </material>',
    '  <material name="waypoint_purple">',
    '    <color rgba="0.5 0.0 1.0 0.8"/>',
    '  </material>',
    '',
    '  <!-- 地面 -->',
    '  <link name="ground">',
    '    <inertial>',
    '      <origin xyz="0 0 0" rpy="0 0 0"/>',
    '      <mass value="0"/>',
    '      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>',
    '    </inertial>',
    '    <visual>',
    '      <origin xyz="0 0 -0.005" rpy="0 0 0"/>',
    '      <geometry>',
    '        <box size="5.0 5.0 0.01"/>',
    '      </geometry>',
    '      <material name="ground_grey"/>',
    '    </visual>',
    '    <collision>',
    '      <origin xyz="0 0 -0.005" rpy="0 0 0"/>',
    '      <geometry>',
    '        <box size="5.0 5.0 0.01"/>',
    '      </geometry>',
    '    </collision>',
    '  </link>',
    '',
]

for i in range(grid_size):
    for j in range(grid_size):
        if layout[i][j] == 1:
            x = j * cell_size - offset
            y = offset - i * cell_size
            z = wall_height / 2
            name = f"wall_{i}_{j}"
            urdf_lines.append(f'  <link name="{name}">')
            urdf_lines.append('    <inertial>')
            urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            urdf_lines.append('      <mass value="0"/>')
            urdf_lines.append('      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>')
            urdf_lines.append('    </inertial>')
            urdf_lines.append('    <visual>')
            urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            urdf_lines.append(f'      <geometry><box size="{cell_size:.6f} {cell_size:.6f} {wall_height}"/></geometry>')
            urdf_lines.append('      <material name="wall_brown"/>')
            urdf_lines.append('    </visual>')
            urdf_lines.append('    <collision>')
            urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            urdf_lines.append(f'      <geometry><box size="{cell_size:.6f} {cell_size:.6f} {wall_height}"/></geometry>')
            urdf_lines.append('    </collision>')
            urdf_lines.append('  </link>')
            urdf_lines.append(f'  <joint name="{name}_joint" type="fixed">')
            urdf_lines.append('    <parent link="ground"/>')
            urdf_lines.append(f'    <child link="{name}"/>')
            urdf_lines.append(f'    <origin xyz="{x:.6f} {y:.6f} {z:.6f}" rpy="0 0 0"/>')
            urdf_lines.append('  </joint>')
            urdf_lines.append('')

# 导航点标记 - 仅作为视觉地标，不影响机器人通行
# 只生成 <visual> 标签，不生成 <collision> 标签
# 这样 waypoint 在视觉上可见但不会被物理引擎检测为障碍物
waypoint_materials = {
    'green': 'start_green',
    'red': 'goal_red',
    'blue': 'waypoint_blue',
    'orange': 'waypoint_orange',
    'purple': 'waypoint_purple'
}

for color, wp in wp_data['waypoints'].items():
    gi, gj = wp['grid_pos']
    wx = gj * cell_size - offset
    wy = offset - gi * cell_size
    material = waypoint_materials.get(color, 'start_green')

    urdf_lines.append(f'  <!-- {wp["name"]} 标记 - 纯视觉地标，无碰撞 -->')
    urdf_lines.append(f'  <link name="{color}_marker">')
    urdf_lines.append('    <inertial>')
    urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
    urdf_lines.append('      <mass value="0"/>')
    urdf_lines.append('      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>')
    urdf_lines.append('    </inertial>')
    # 只有 visual 没有 collision
    urdf_lines.append('    <visual>')
    urdf_lines.append('      <origin xyz="0 0 0.005" rpy="0 0 0"/>')
    urdf_lines.append(f'      <geometry><cylinder radius="{cell_size*0.25:.6f}" length="0.01"/></geometry>')
    urdf_lines.append(f'      <material name="{material}"/>')
    urdf_lines.append('    </visual>')
    urdf_lines.append('  </link>')
    urdf_lines.append(f'  <joint name="{color}_marker_joint" type="fixed">')
    urdf_lines.append('    <parent link="ground"/>')
    urdf_lines.append(f'    <child link="{color}_marker"/>')
    urdf_lines.append(f'    <origin xyz="{wx:.6f} {wy:.6f} 0.005" rpy="0 0 0"/>')
    urdf_lines.append('  </joint>')
    urdf_lines.append('')

urdf_lines.append('</robot>')

with open('urdf/maze.urdf', 'w', encoding='utf-8') as f:
    f.write('\n'.join(urdf_lines))

wall_count = sum(sum(row) for row in layout)
wp_count = len(wp_data['waypoints'])
print(f"Generated maze.urdf with {wall_count} walls and {wp_count} waypoints")
