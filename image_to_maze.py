"""
图片转迷宫URDF程序
调用 Kimi K2.6 视觉大模型分析迷宫图片，生成 maze_layout.json 和 maze.urdf
"""

import base64
import json
import os
import sys

from anthropic import Anthropic


API_KEY = os.environ.get("KIMI_API_KEY", "")
BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.kimi.com/coding/")
MODEL = "kimi-k2-0711-chat"

SYSTEM_PROMPT = """你是一个迷宫图像分析专家。用户会给你一张迷宫图片，请你分析图片中的迷宫结构，输出一个 JSON 格式的迷宫布局。

关键规则：
1. 迷宫由网格组成，墙壁用1表示，通道用0表示
2. 最外两行和最外两列必须全是墙壁(1)，形成厚边界
3. 内部区域以通道(0)为主，只在必要位置放置墙壁(1)来形成迷宫路径
4. 迷宫内部的墙壁应该稀疏，通道应该占大部分面积（通道占比约60-70%）
5. 墙壁的作用是分隔出走廊和岔路，不是填满空间
6. 必须存在从起点到终点的可行路径
7. 网格大小建议15，cell_size固定为0.4

请严格按照以下JSON格式输出，不要输出任何其他文字：
{
  "grid_size": 15,
  "cell_size": 0.4,
  "maze_size": 6.0,
  "wall_height": 0.3,
  "start": [起始行, 起始列],
  "goal": [目标行, 目标列],
  "layout": [
    [1, 1, 1, ...],
    [1, 1, 1, ...],
    [1, 1, 0, ...],
    ...
  ]
}

其中 layout 是一个 15x15 的二维数组，1=墙壁，0=通道。
前两行和最后两行全是1，前两列和最后两列全是1。
内部区域(行2-12, 列2-12)以0为主，只在关键位置放1形成迷宫结构。
start 和 goal 是通道位置(值为0的格子)。

示例内部结构参考（注意通道远多于墙壁）：
行2: [1,1,0,0,0,1,0,0,0,0,0,0,0,1,1]  — 长走廊
行3: [1,1,0,1,0,1,0,1,1,1,1,1,0,1,1]  — 两侧有短墙
行6: [1,1,0,1,0,0,0,1,1,1,1,1,0,1,1]  — 拐角处开口
行10:[1,1,1,1,0,0,0,0,0,0,0,0,0,1,1]  — 横向长走廊
"""


def encode_image(image_path: str) -> str:
    """将图片编码为base64字符串"""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def analyze_maze_image(image_path: str) -> dict:
    """调用Kimi K2.6视觉模型分析迷宫图片"""
    print(f"Reading image: {image_path}")
    img_b64 = encode_image(image_path)

    # 判断图片格式
    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/png")

    client = Anthropic(base_url=BASE_URL, api_key=API_KEY)

    print("Calling Kimi K2.6 vision API...")
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": img_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "请分析这张迷宫图片，输出迷宫的网格布局JSON。尽量保持与图片一致的迷宫结构。",
                    },
                ],
            }
        ],
    )

    text = response.content[0].text.strip()
    print(f"\nLLM response ({len(text)} chars):")
    print(text[:500] + "..." if len(text) > 500 else text)

    # 解析JSON
    return parse_layout_json(text)


def parse_layout_json(text: str) -> dict:
    """从LLM返回文本中解析迷宫布局JSON"""
    # 尝试直接解析
    try:
        result = json.loads(text)
        if validate_layout(result):
            return result
    except json.JSONDecodeError:
        pass

    # 尝试提取JSON块
    import re
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            result = json.loads(match.group())
            if validate_layout(result):
                return result
        except json.JSONDecodeError:
            pass

    print("ERROR: Failed to parse LLM response as valid layout JSON")
    return None


def validate_layout(data: dict) -> bool:
    """验证迷宫布局数据是否合法"""
    if "grid_size" not in data or "layout" not in data:
        print("ERROR: Missing grid_size or layout field")
        return False

    grid_size = data["grid_size"]
    layout = data["layout"]

    if len(layout) != grid_size:
        print(f"ERROR: layout rows ({len(layout)}) != grid_size ({grid_size})")
        return False

    for i, row in enumerate(layout):
        if len(row) != grid_size:
            print(f"ERROR: layout row {i} length ({len(row)}) != grid_size ({grid_size})")
            return False

    # 检查最外两行和最外两列是否都是墙
    for j in range(grid_size):
        if layout[0][j] != 1 or layout[1][j] != 1:
            print(f"ERROR: Top two rows not all walls")
            return False
        if layout[grid_size - 2][j] != 1 or layout[grid_size - 1][j] != 1:
            print(f"ERROR: Bottom two rows not all walls")
            return False
    for i in range(grid_size):
        if layout[i][0] != 1 or layout[i][1] != 1:
            print(f"ERROR: Left two columns not all walls")
            return False
        if layout[i][grid_size - 2] != 1 or layout[i][grid_size - 1] != 1:
            print(f"ERROR: Right two columns not all walls")
            return False

    # 检查通道占比
    total_inner = (grid_size - 4) * (grid_size - 4)
    passage_count = 0
    for i in range(2, grid_size - 2):
        for j in range(2, grid_size - 2):
            if layout[i][j] == 0:
                passage_count += 1
    ratio = passage_count / total_inner if total_inner > 0 else 0
    print(f"Layout validated: {grid_size}x{grid_size} grid, inner passage ratio: {ratio:.1%}")
    if ratio < 0.4:
        print(f"WARNING: Passage ratio too low ({ratio:.1%}), expected ~60-70%")

    return True


def generate_urdf(layout_data: dict, output_dir: str = "urdf"):
    """根据迷宫布局数据生成 maze_layout.json 和 maze.urdf"""
    grid_size = layout_data["grid_size"]
    cell_size = layout_data.get("cell_size", 0.4)
    wall_height = layout_data.get("wall_height", 0.3)
    layout = layout_data["layout"]
    start = layout_data.get("start", [1, 1])
    goal = layout_data.get("goal", [grid_size - 2, grid_size - 2])
    maze_size = grid_size * cell_size

    # 生成 maze_layout.json
    layout_json = {
        "grid_size": grid_size,
        "cell_size": cell_size,
        "maze_size": maze_size,
        "wall_height": wall_height,
        "start": start,
        "goal": goal,
        "waypoints": {
            "green": {"name": "Start", "grid_pos": start},
            "red": {"name": "Goal", "grid_pos": goal},
        },
        "layout": layout,
    }

    layout_path = os.path.join(output_dir, "maze_layout.json")
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout_json, f, indent=2, ensure_ascii=False)
    print(f"Generated: {layout_path}")

    # 生成 waypoints.json
    waypoints_json = {
        "waypoints": {
            "green": {
                "name": "Start",
                "grid_pos": start,
                "color": [0, 1, 0],
            },
            "red": {
                "name": "Goal",
                "grid_pos": goal,
                "color": [1, 0, 0],
            },
        }
    }
    waypoints_path = os.path.join(output_dir, "waypoints.json")
    with open(waypoints_path, "w", encoding="utf-8") as f:
        json.dump(waypoints_json, f, indent=2, ensure_ascii=False)
    print(f"Generated: {waypoints_path}")

    # 生成 maze.urdf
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
        '',
        '  <!-- Ground -->',
        '  <link name="ground">',
        '    <inertial>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <mass value="0"/>',
        '      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>',
        '    </inertial>',
        '    <visual>',
        '      <origin xyz="0 0 -0.005" rpy="0 0 0"/>',
        '      <geometry>',
        f'        <box size="{maze_size + 1:.1f} {maze_size + 1:.1f} 0.01"/>',
        '      </geometry>',
        '      <material name="ground_grey"/>',
        '    </visual>',
        '    <collision>',
        '      <origin xyz="0 0 -0.005" rpy="0 0 0"/>',
        '      <geometry>',
        f'        <box size="{maze_size + 1:.1f} {maze_size + 1:.1f} 0.01"/>',
        '      </geometry>',
        '    </collision>',
        '  </link>',
        '',
    ]

    # 墙壁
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

    # 起点标记
    si, sj = start
    sx = sj * cell_size - offset
    sy = offset - si * cell_size
    urdf_lines.append('  <!-- Start marker -->')
    urdf_lines.append('  <link name="green_marker">')
    urdf_lines.append('    <inertial>')
    urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
    urdf_lines.append('      <mass value="0"/>')
    urdf_lines.append('      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>')
    urdf_lines.append('    </inertial>')
    urdf_lines.append('    <visual>')
    urdf_lines.append('      <origin xyz="0 0 0.005" rpy="0 0 0"/>')
    urdf_lines.append(f'      <geometry><cylinder radius="{cell_size * 0.25:.6f}" length="0.01"/></geometry>')
    urdf_lines.append('      <material name="start_green"/>')
    urdf_lines.append('    </visual>')
    urdf_lines.append('  </link>')
    urdf_lines.append('  <joint name="green_marker_joint" type="fixed">')
    urdf_lines.append('    <parent link="ground"/>')
    urdf_lines.append('    <child link="green_marker"/>')
    urdf_lines.append(f'    <origin xyz="{sx:.6f} {sy:.6f} 0.005" rpy="0 0 0"/>')
    urdf_lines.append('  </joint>')
    urdf_lines.append('')

    # 终点标记
    gi, gj = goal
    gx = gj * cell_size - offset
    gy = offset - gi * cell_size
    urdf_lines.append('  <!-- Goal marker -->')
    urdf_lines.append('  <link name="red_marker">')
    urdf_lines.append('    <inertial>')
    urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
    urdf_lines.append('      <mass value="0"/>')
    urdf_lines.append('      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>')
    urdf_lines.append('    </inertial>')
    urdf_lines.append('    <visual>')
    urdf_lines.append('      <origin xyz="0 0 0.005" rpy="0 0 0"/>')
    urdf_lines.append(f'      <geometry><cylinder radius="{cell_size * 0.25:.6f}" length="0.01"/></geometry>')
    urdf_lines.append('      <material name="goal_red"/>')
    urdf_lines.append('    </visual>')
    urdf_lines.append('  </link>')
    urdf_lines.append('  <joint name="red_marker_joint" type="fixed">')
    urdf_lines.append('    <parent link="ground"/>')
    urdf_lines.append('    <child link="red_marker"/>')
    urdf_lines.append(f'    <origin xyz="{gx:.6f} {gy:.6f} 0.005" rpy="0 0 0"/>')
    urdf_lines.append('  </joint>')
    urdf_lines.append('')

    urdf_lines.append('</robot>')

    urdf_path = os.path.join(output_dir, "maze.urdf")
    with open(urdf_path, "w", encoding="utf-8") as f:
        f.write('\n'.join(urdf_lines))

    wall_count = sum(sum(row) for row in layout)
    print(f"Generated: {urdf_path} ({wall_count} walls)")


def main():
    if len(sys.argv) < 2:
        image_path = r"E:\vln_xz\maze_demo.png"
    else:
        image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"ERROR: Image not found: {image_path}")
        sys.exit(1)

    # Step 1: 调用视觉大模型分析图片
    layout_data = analyze_maze_image(image_path)

    if layout_data is None:
        print("ERROR: Failed to analyze maze image")
        sys.exit(1)

    # Step 2: 生成URDF文件
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "urdf")
    os.makedirs(output_dir, exist_ok=True)

    generate_urdf(layout_data, output_dir)
    print("\nDone! Generated maze_layout.json, waypoints.json, and maze.urdf")


if __name__ == "__main__":
    main()
