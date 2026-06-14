"""
项目逻辑框图生成器
生成 VLN-XZ 项目的系统架构流程图
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 创建画布
fig, ax = plt.subplots(1, 1, figsize=(16, 12))
ax.set_xlim(0, 16)
ax.set_ylim(0, 12)
ax.axis('off')

# 定义颜色方案
colors = {
    'input': '#E3F2FD',      # 浅蓝 - 用户输入
    'llm': '#FFF3E0',        # 浅橙 - LLM模块
    'planning': '#E8F5E9',   # 浅绿 - 规划模块
    'control': '#FCE4EC',    # 浅粉 - 控制模块
    'sensor': '#F3E5F5',     # 浅紫 - 传感器模块
    'env': '#ECEFF1',        # 浅灰 - 环境模块
    'output': '#FFFDE7',     # 浅黄 - 输出模块
}

def draw_box(ax, x, y, width, height, text, color, fontsize=10, bold=False):
    """绘制带文字的矩形框"""
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle="round,pad=0.05,rounding_size=0.2",
                         facecolor=color, edgecolor='#333333', linewidth=2)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + width/2, y + height/2, text,
            ha='center', va='center', fontsize=fontsize,
            fontweight=weight, wrap=True)

def draw_arrow(ax, start, end, color='#666666', style='simple'):
    """绘制箭头"""
    arrow = FancyArrowPatch(start, end,
                            arrowstyle='->,head_length=8,head_width=5',
                            connectionstyle='arc3,rad=0',
                            color=color, linewidth=2)
    ax.add_patch(arrow)

# ========== 第一层：用户输入 ==========
draw_box(ax, 6, 10.5, 4, 0.8, '用户自然语言指令\n"先到蓝点，停留3秒"', colors['input'], fontsize=11, bold=True)

# ========== 第二层：LLM解析 ==========
draw_box(ax, 5.5, 8.5, 5, 1.2, 'LLM Planner\n(Kimi K2.6 API)', colors['llm'], fontsize=12, bold=True)
draw_arrow(ax, (8, 10.5), (8, 9.7))

# LLM输出
draw_box(ax, 11, 8.7, 3.5, 0.8, '结构化任务列表\n[move, wait, rotate]', colors['llm'], fontsize=9)
draw_arrow(ax, (10.5, 9.1), (11, 9.1))

# ========== 第三层：任务执行 ==========
draw_box(ax, 5.5, 6.5, 5, 1.2, 'Task Executor\n任务调度器', colors['planning'], fontsize=12, bold=True)
draw_arrow(ax, (8, 8.5), (8, 7.7))
draw_arrow(ax, (11, 8.7), (11, 7.7), style='simple')
# 连接到任务执行器
ax.annotate('', xy=(10.5, 7.1), xytext=(11, 8.3),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=2,
                          connectionstyle='angle,angleA=0,angleB=90'))

# ========== 第四层：三种任务类型 ==========
# Move任务
draw_box(ax, 1, 4.5, 2.8, 1.2, 'Move Task\nA*路径规划', colors['planning'], fontsize=10)
draw_arrow(ax, (5.5, 7.1), (3.8, 5.7), color='#4CAF50')

# Wait任务
draw_box(ax, 5.5, 4.5, 2.8, 1.2, 'Wait Task\n计时等待', colors['planning'], fontsize=10)
draw_arrow(ax, (8, 6.5), (8, 5.7), color='#4CAF50')

# Rotate任务
draw_box(ax, 9.5, 4.5, 2.8, 1.2, 'Rotate Task\n原地旋转', colors['planning'], fontsize=10)
draw_arrow(ax, (10.5, 7.1), (10.9, 5.7), color='#4CAF50')

# ========== 第五层：导航控制 ==========
draw_box(ax, 3, 2.5, 4, 1.2, 'Navigator\n导航控制器\n(比例控制)', colors['control'], fontsize=11, bold=True)
draw_arrow(ax, (2.4, 4.5), (5, 3.7), color='#E91E63')

# ========== 第六层：环境与传感器 ==========
# 迷宫环境
draw_box(ax, 0.5, 0.5, 3, 1.2, 'Maze Environment\n迷宫仿真环境\n(栅格地图+导航点)', colors['env'], fontsize=10)
draw_arrow(ax, (2, 1.7), (5, 2.5), color='#607D8B')

# 拓扑地图
draw_box(ax, 4, 0.5, 3.5, 1.2, 'Topological Map\n拓扑语义地图\n(节点+边+描述)', colors['env'], fontsize=10)
draw_arrow(ax, (5.75, 1.7), (5.75, 2.5), color='#607D8B')
draw_arrow(ax, (2, 1.2), (4, 1.2), color='#607D8B')  # 从迷宫到拓扑地图

# 机器人
draw_box(ax, 8, 0.5, 3, 1.2, 'Desktop Robot\n桌面机器人\n(差速底盘+RGB相机)', colors['sensor'], fontsize=10)
draw_arrow(ax, (5, 2.5), (9.5, 1.7), color='#9C27B0')

# Visual SLAM
draw_box(ax, 11.5, 0.5, 3.5, 1.2, 'Visual SLAM\n单目视觉SLAM\n(ORB+光流跟踪)', colors['sensor'], fontsize=10)
draw_arrow(ax, (9.5, 1.2), (11.5, 1.2), color='#9C27B0')

# ========== 控制回路 ==========
# 导航器到机器人
draw_arrow(ax, (7, 3.1), (8, 1.7), color='#E91E63')

# 机器人到SLAM
draw_arrow(ax, (11, 1.2), (11.5, 1.2), color='#9C27B0')

# SLAM反馈到导航器（虚线）
ax.annotate('', xy=(7, 2.5), xytext=(11.5, 1.7),
            arrowprops=dict(arrowstyle='->', color='#9C27B0', lw=1.5,
                          linestyle='dashed',
                          connectionstyle='angle3,angleA=0,angleB=-90'))

# ========== GUI输出 ==========
draw_box(ax, 12.5, 6.5, 3, 1.2, 'GUI Interface\n可视化界面\n(仿真+地图+相机)', colors['output'], fontsize=10)

# 从各模块到GUI的连接
ax.annotate('', xy=(12.5, 7.1), xytext=(10.5, 7.1),
            arrowprops=dict(arrowstyle='->', color='#FFC107', lw=1.5))
ax.annotate('', xy=(12.5, 6.8), xytext=(9.5, 5.7),
            arrowprops=dict(arrowstyle='->', color='#FFC107', lw=1.5,
                          connectionstyle='angle3,angleA=-90,angleB=0'))
ax.annotate('', xy=(12.5, 6.5), xytext=(13.25, 1.7),
            arrowprops=dict(arrowstyle='->', color='#FFC107', lw=1.5,
                          connectionstyle='angle3,angleA=90,angleB=0'))

# ========== 标题 ==========
ax.text(8, 11.5, 'VLN-XZ 项目逻辑框图', ha='center', va='center',
        fontsize=16, fontweight='bold', color='#333333')

# ========== 图例 ==========
legend_items = [
    ('用户输入', colors['input']),
    ('LLM模块', colors['llm']),
    ('规划模块', colors['planning']),
    ('控制模块', colors['control']),
    ('传感器模块', colors['sensor']),
    ('环境模块', colors['env']),
    ('输出模块', colors['output']),
]

for i, (label, color) in enumerate(legend_items):
    x = 0.3 + i * 2.2
    rect = mpatches.Rectangle((x, 11.8), 0.3, 0.15, facecolor=color, edgecolor='#333')
    ax.add_patch(rect)
    ax.text(x + 0.5, 11.88, label, fontsize=8, va='center')

plt.tight_layout()
plt.savefig('project_logic_diagram.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("逻辑框图已保存: project_logic_diagram.png")
plt.show()