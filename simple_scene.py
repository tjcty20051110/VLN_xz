"""
简单仿真场景模块

定义6个彩色物体作为语义地标，沿可通行路径排列（L形路径），
用于视觉语言导航(VLN)的简单测试场景。
物体碰撞形状极小，不会阻挡机器人通行。
"""

import os
import pybullet as p

# 场景物体定义
# 每个物体包含：名称、颜色(RGB)、形状、位置、尺寸信息
LANDMARK_OBJECTS = [
    {
        'name': '红色方块',
        'color_rgb': [1.0, 0.0, 0.0],
        'color': 'red',
        'shape': 'box',
        'position': [0.5, 0.3, 0.15],
        'size': [0.15, 0.15, 0.3],  # [l, w, h]
    },
    {
        'name': '黄色球体',
        'color_rgb': [1.0, 1.0, 0.0],
        'color': 'yellow',
        'shape': 'sphere',
        'position': [1.0, -0.2, 0.1],
        'radius': 0.1,
    },
    {
        'name': '蓝色方块',
        'color_rgb': [0.0, 0.0, 1.0],
        'color': 'blue',
        'shape': 'box',
        'position': [1.5, 0.2, 0.15],
        'size': [0.15, 0.15, 0.3],
    },
    {
        'name': '绿色方块',
        'color_rgb': [0.0, 1.0, 0.0],
        'color': 'green',
        'shape': 'box',
        'position': [2.0, -0.1, 0.15],
        'size': [0.12, 0.12, 0.25],
    },
    {
        'name': '紫色圆柱',
        'color_rgb': [0.6, 0.0, 0.8],
        'color': 'purple',
        'shape': 'cylinder',
        'position': [2.5, 0.15, 0.15],
        'radius': 0.08,
        'height': 0.3,
    },
    {
        'name': '橙色方块',
        'color_rgb': [1.0, 0.5, 0.0],
        'color': 'orange',
        'shape': 'box',
        'position': [3.0, 0.0, 0.15],
        'size': [0.2, 0.1, 0.2],
    },
]

# 碰撞形状缩放因子（碰撞形状 = 视觉形状 × 此因子），越小越不影响通行
COLLISION_SCALE = 0.2

# URDF输出目录和文件名
URDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'urdf')
URDF_FILENAME = 'simple_scene.urdf'


def create_simple_scene():
    """
    在PyBullet中创建简单场景：加载地面和6个语义地标物体。

    返回:
        dict: {
            'object_ids': [int, ...],   # PyBullet物体ID列表
            'object_info': [dict, ...],  # 每个物体的详细信息
        }
    """
    object_ids = []
    object_info = []

    for obj_def in LANDMARK_OBJECTS:
        shape = obj_def['shape']
        pos = obj_def['position']
        color_rgb = obj_def['color_rgb']

        # 创建视觉形状
        if shape == 'box':
            half_extents = [s / 2.0 for s in obj_def['size']]
            visual_shape_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=color_rgb + [1.0],
            )
            # 碰撞形状极小，不阻挡机器人
            collision_half = [s * COLLISION_SCALE / 2.0 for s in obj_def['size']]
            collision_shape_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=collision_half,
            )
        elif shape == 'sphere':
            radius = obj_def['radius']
            visual_shape_id = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=radius,
                rgbaColor=color_rgb + [1.0],
            )
            collision_shape_id = p.createCollisionShape(
                p.GEOM_SPHERE,
                radius=radius * COLLISION_SCALE,
            )
        elif shape == 'cylinder':
            radius = obj_def['radius']
            height = obj_def['height']
            visual_shape_id = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=color_rgb + [1.0],
            )
            collision_shape_id = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=radius * COLLISION_SCALE,
                height=height * COLLISION_SCALE,
            )
        else:
            raise ValueError(f"不支持的形状类型: {shape}")

        # 创建物体（静态，mass=0）
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape_id,
            baseVisualShapeIndex=visual_shape_id,
            basePosition=pos,
        )

        object_ids.append(body_id)

        # 构建物体信息字典
        info = {
            'name': obj_def['name'],
            'color': obj_def['color'],
            'shape': shape,
            'position': list(pos),
        }
        if shape == 'box':
            info['size'] = list(obj_def['size'])
        elif shape == 'sphere':
            info['radius'] = obj_def['radius']
        elif shape == 'cylinder':
            info['radius'] = obj_def['radius']
            info['height'] = obj_def['height']

        object_info.append(info)

    return {
        'object_ids': object_ids,
        'object_info': object_info,
    }


def generate_scene_urdf():
    """
    生成简单场景的URDF文件，保存到 urdf/simple_scene.urdf。

    返回:
        str: 生成的URDF文件路径
    """
    os.makedirs(URDF_DIR, exist_ok=True)
    urdf_path = os.path.join(URDF_DIR, URDF_FILENAME)

    lines = []
    lines.append('<?xml version="1.0" ?>')
    lines.append('<robot name="simple_scene">')
    lines.append('')

    for i, obj_def in enumerate(LANDMARK_OBJECTS):
        shape = obj_def['shape']
        pos = obj_def['position']
        color_rgb = obj_def['color_rgb']
        link_name = f"{obj_def['color']}_{shape}_{i}"

        lines.append(f'  <link name="{link_name}">')

        # 视觉形状
        lines.append('    <visual>')
        lines.append(f'      <origin xyz="{pos[0]} {pos[1]} {pos[2]}" rpy="0 0 0"/>')
        if shape == 'box':
            sx, sy, sz = obj_def['size']
            lines.append(f'      <geometry><box size="{sx} {sy} {sz}"/></geometry>')
        elif shape == 'sphere':
            lines.append(f'      <geometry><sphere radius="{obj_def["radius"]}"/></geometry>')
        elif shape == 'cylinder':
            lines.append(f'      <geometry><cylinder radius="{obj_def["radius"]}" length="{obj_def["height"]}"/></geometry>')
        lines.append('      <material name="">')
        lines.append(f'        <color rgba="{color_rgb[0]} {color_rgb[1]} {color_rgb[2]} 1"/>')
        lines.append('      </material>')
        lines.append('    </visual>')

        # 碰撞形状（极小，不影响通行）
        lines.append('    <collision>')
        lines.append(f'      <origin xyz="{pos[0]} {pos[1]} {pos[2]}" rpy="0 0 0"/>')
        if shape == 'box':
            sx, sy, sz = obj_def['size']
            cs = COLLISION_SCALE
            lines.append(f'      <geometry><box size="{round(sx*cs,4)} {round(sy*cs,4)} {round(sz*cs,4)}"/></geometry>')
        elif shape == 'sphere':
            lines.append(f'      <geometry><sphere radius="{round(obj_def["radius"] * COLLISION_SCALE,4)}"/></geometry>')
        elif shape == 'cylinder':
            lines.append(f'      <geometry><cylinder radius="{round(obj_def["radius"] * COLLISION_SCALE,4)}" length="{round(obj_def["height"] * COLLISION_SCALE,4)}"/></geometry>')
        lines.append('    </collision>')

        lines.append('  </link>')
        lines.append('')

    lines.append('</robot>')

    with open(urdf_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return urdf_path


def get_scene_urdf_path():
    """
    返回简单场景URDF文件的路径。

    返回:
        str: URDF文件的绝对路径
    """
    return os.path.join(URDF_DIR, URDF_FILENAME)


if __name__ == '__main__':
    import pybullet as p
    import pybullet_data
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    result = create_simple_scene()
    print(f"Created {len(result['object_ids'])} objects")
    for info in result['object_info']:
        print(f"  {info['name']}: {info['shape']} at {info['position']}")
    generate_scene_urdf()
    p.disconnect()
