"""单目视觉SLAM接口模块
封装 MonocularSLAM 为独立可调用的函数式接口
"""
import numpy as np
from visual_slam import MonocularSLAM


def slam_init(camera_matrix=None, max_features=500):
    """初始化SLAM，返回 MonocularSLAM 实例"""
    return MonocularSLAM(camera_matrix=camera_matrix, max_features=max_features)


def slam_process(slam, rgb_image, odometry_pose=None):
    """处理一帧图像，返回带特征点可视化的RGB图像"""
    return slam.process_frame(rgb_image, odometry_pose=odometry_pose)


def slam_get_pose(slam):
    """获取当前位姿估计 [x, y, yaw]"""
    return slam.get_pose()


def slam_get_map(slam):
    """获取2D俯视地图图像（BGR格式）"""
    return slam.get_map_image()


def slam_get_trajectory(slam):
    """获取轨迹点列表"""
    return slam.get_trajectory()


def slam_reset(slam):
    """重置SLAM状态"""
    slam.reset()
