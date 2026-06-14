"""
单目视觉SLAM
基于特征点跟踪和里程计融合的简单SLAM实现
支持稀疏地图构建和2D可视化
"""
import cv2
import numpy as np
from collections import deque

class MonocularSLAM:
    """
    单目视觉SLAM
    使用ORB特征点 + 光流跟踪 + 里程计融合
    构建稀疏特征点地图
    """
    def __init__(self, camera_matrix=None, max_features=500):
        # 相机内参 (默认640x480, fov=60度)
        if camera_matrix is None:
            fx = fy = 554.26  # 640x480, fov=60度
            cx, cy = 320, 240
            self.camera_matrix = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ], dtype=np.float32)
        else:
            self.camera_matrix = camera_matrix

        self.dist_coeffs = np.zeros((4, 1))

        # ORB特征检测器
        self.orb = cv2.ORB_create(nfeatures=max_features)

        # 光流参数
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        # 状态
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None

        # 位姿估计
        self.position = np.array([0.0, 0.0, 0.0])  # x, y, z
        self.orientation = 0.0  # yaw角

        # 地图点 - 稀疏3D特征点
        self.map_points = []  # 3D点列表 [(x,y,z), ...]
        self.map_colors = []  # 对应颜色 [(r,g,b), ...]
        self.keyframe_poses = []  # 关键帧位姿

        # 轨迹
        self.trajectory = deque(maxlen=1000)
        self.trajectory.append(self.position.copy())

        # 帧计数
        self.frame_count = 0
        self.keyframe_interval = 5

        # 尺度估计
        self.scale = 1.0
        self.scale_initialized = False

        # 地图可视化参数
        self.map_size = 400  # 地图图像大小
        self.map_scale = 40.0  # 像素/米
        self.map_center = np.array([self.map_size // 2, self.map_size // 2])

    def process_frame(self, rgb_image, odometry_pose=None):
        """
        处理一帧图像
        rgb_image: RGB图像
        odometry_pose: [x, y, yaw] 里程计位姿（用于尺度恢复）
        返回: 处理后的图像（带可视化）
        """
        self.frame_count += 1
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

        if self.prev_frame is None:
            # 第一帧
            self.prev_frame = gray
            self.prev_keypoints = self.orb.detect(gray, None)
            self.prev_keypoints, self.prev_descriptors = self.orb.compute(gray, self.prev_keypoints)
            self.prev_keypoints = np.array([[kp.pt[0], kp.pt[1]] for kp in self.prev_keypoints], dtype=np.float32)
            # 保存第一帧位姿作为关键帧
            self.keyframe_poses.append((self.position.copy(), self.orientation))
            return rgb_image

        # 检查是否有足够的特征点进行光流跟踪
        if self.prev_keypoints is None or len(self.prev_keypoints) < 8:
            # 特征点不足，重新检测
            self.prev_frame = gray
            keypoints = self.orb.detect(gray, None)
            keypoints, descriptors = self.orb.compute(gray, keypoints)
            self.prev_keypoints = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)
            self.prev_descriptors = descriptors
            return rgb_image

        # 光流跟踪
        curr_keypoints, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_frame, gray, self.prev_keypoints, None, **self.lk_params
        )

        if curr_keypoints is None or len(curr_keypoints) < 8:
            # 跟踪失败，重新检测特征
            self.prev_frame = gray
            keypoints = self.orb.detect(gray, None)
            keypoints, descriptors = self.orb.compute(gray, keypoints)
            self.prev_keypoints = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)
            self.prev_descriptors = descriptors
            return rgb_image

        # 筛选好的跟踪点
        status = status.flatten().astype(bool)
        prev_pts = self.prev_keypoints[status]
        curr_pts = curr_keypoints[status]

        # 保存旧位姿用于三角化
        old_position = self.position.copy()
        old_orientation = self.orientation

        # 使用本质矩阵估计运动
        if len(prev_pts) >= 8:
            E, mask = cv2.findEssentialMat(
                curr_pts, prev_pts,
                self.camera_matrix,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.0
            )

            if E is not None:
                _, R, t, mask = cv2.recoverPose(E, curr_pts, prev_pts, self.camera_matrix)

                # 更新位姿
                self._update_pose(R, t, odometry_pose)

                # 三角化恢复3D地图点
                self._triangulate_points(prev_pts, curr_pts, old_position, old_orientation, rgb_image)

        # 更新关键帧
        self.prev_frame = gray.copy()

        # 每隔一定帧数重新检测特征
        if self.frame_count % self.keyframe_interval == 0:
            keypoints = self.orb.detect(gray, None)
            keypoints, self.prev_descriptors = self.orb.compute(gray, keypoints)
            self.prev_keypoints = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)
            # 保存关键帧位姿
            self.keyframe_poses.append((self.position.copy(), self.orientation))
        else:
            self.prev_keypoints = curr_pts

        # 可视化
        vis_image = self._visualize(rgb_image, curr_pts)

        return vis_image

    def _update_pose(self, R, t, odometry_pose):
        """
        更新位姿
        R: 旋转矩阵 (3x3)
        t: 平移向量 (3x1)
        odometry_pose: [x, y, yaw] 里程计位姿
        """
        # 从旋转矩阵提取yaw角
        yaw = np.arctan2(R[1, 0], R[0, 0])

        # 尺度恢复（使用里程计）
        if odometry_pose is not None:
            if not self.scale_initialized:
                self.scale = 1.0
                self.scale_initialized = True

            # 融合里程计和视觉
            # 使用里程计提供尺度，视觉提供方向
            dx = odometry_pose[0] - self.position[0]
            dy = odometry_pose[1] - self.position[1]

            # 平滑更新
            alpha = 0.95  # 里程计权重（仿真中里程计可靠，视觉仅辅助建图）
            self.position[0] = alpha * odometry_pose[0] + (1 - alpha) * (self.position[0] + t[0, 0] * self.scale)
            self.position[1] = alpha * odometry_pose[1] + (1 - alpha) * (self.position[1] + t[1, 0] * self.scale)
            self.orientation = alpha * odometry_pose[2] + (1 - alpha) * (self.orientation + yaw)
        else:
            # 纯视觉里程计（无尺度）
            self.position[0] += t[0, 0] * 0.01  # 使用小尺度
            self.position[1] += t[1, 0] * 0.01
            self.orientation += yaw * 0.5

        # 保存轨迹
        self.trajectory.append(self.position.copy())

    def _triangulate_points(self, prev_pts, curr_pts, prev_pos, prev_yaw, rgb_image):
        """
        三角化恢复3D地图点
        prev_pts: 前一帧特征点 (N,2)
        curr_pts: 当前帧特征点 (N,2)
        prev_pos: 前一帧位置 [x,y,z]
        prev_yaw: 前一帧偏航角
        """
        if len(prev_pts) < 8 or len(curr_pts) < 8:
            return

        # 构建投影矩阵
        # 前一帧的相机位姿
        R_prev = np.array([
            [np.cos(prev_yaw), -np.sin(prev_yaw), 0],
            [np.sin(prev_yaw), np.cos(prev_yaw), 0],
            [0, 0, 1]
        ])
        t_prev = -R_prev @ np.array([prev_pos[0], prev_pos[1], 0.1])  # 假设相机高度0.1m
        P_prev = self.camera_matrix @ np.hstack([R_prev, t_prev.reshape(3, 1)])

        # 当前帧的相机位姿
        R_curr = np.array([
            [np.cos(self.orientation), -np.sin(self.orientation), 0],
            [np.sin(self.orientation), np.cos(self.orientation), 0],
            [0, 0, 1]
        ])
        t_curr = -R_curr @ np.array([self.position[0], self.position[1], 0.1])
        P_curr = self.camera_matrix @ np.hstack([R_curr, t_curr.reshape(3, 1)])

        # 三角化
        points_4d = cv2.triangulatePoints(P_prev, P_curr, prev_pts.T, curr_pts.T)
        points_3d = points_4d[:3] / points_4d[3]

        # 筛选有效的3D点（在相机前方且不太远）
        for i in range(points_3d.shape[1]):
            pt = points_3d[:, i]
            # 检查深度是否为正
            if pt[2] > 0.1 and pt[2] < 5.0:
                # 检查是否已有相近的点（去重）
                is_new = True
                for existing_pt in self.map_points:
                    dist = np.linalg.norm(pt - existing_pt)
                    if dist < 0.1:  # 10cm内视为同一点
                        is_new = False
                        break

                if is_new and len(self.map_points) < 5000:  # 限制地图点数量
                    self.map_points.append(pt.copy())
                    # 保存对应像素的颜色
                    u, v = int(curr_pts[i][0]), int(curr_pts[i][1])
                    if 0 <= u < rgb_image.shape[1] and 0 <= v < rgb_image.shape[0]:
                        color = rgb_image[v, u]
                        self.map_colors.append((int(color[0]), int(color[1]), int(color[2])))
                    else:
                        self.map_colors.append((128, 128, 128))

    def _visualize(self, rgb_image, keypoints):
        """
        可视化SLAM结果（相机视图）
        """
        vis = rgb_image.copy()

        # 绘制特征点
        for pt in keypoints:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)

        # 绘制位姿信息
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(vis, f"Position: ({self.position[0]:.2f}, {self.position[1]:.2f})",
                    (10, 30), font, 0.6, (255, 0, 0), 2)
        cv2.putText(vis, f"Yaw: {np.degrees(self.orientation):.1f} deg",
                    (10, 60), font, 0.6, (255, 0, 0), 2)
        cv2.putText(vis, f"Features: {len(keypoints)}",
                    (10, 90), font, 0.6, (255, 0, 0), 2)
        cv2.putText(vis, f"Map Points: {len(self.map_points)}",
                    (10, 120), font, 0.6, (255, 0, 0), 2)

        return vis

    def get_map_image(self, maze_layout=None, cell_size=None, start_pos=None, goal_pos=None):
        """
        生成2D俯视地图图像（美化版）
        maze_layout: 迷宫布局（可选，用于绘制迷宫边界）
        cell_size: 格子大小（可选）
        start_pos: 起点世界坐标 [x,y]（可选）
        goal_pos: 终点世界坐标 [x,y]（可选）
        返回: BGR格式的地图图像
        """
        # 创建浅灰色背景
        map_img = np.full((self.map_size, self.map_size, 3), (240, 240, 240), dtype=np.uint8)

        # 绘制网格线（淡灰色）
        grid_spacing = int(0.4 * self.map_scale)  # 每0.4米一条线
        for i in range(0, self.map_size, grid_spacing):
            cv2.line(map_img, (i, 0), (i, self.map_size), (220, 220, 220), 1)
            cv2.line(map_img, (0, i), (self.map_size, i), (220, 220, 220), 1)

        # 绘制迷宫（如果提供）
        if maze_layout is not None and cell_size is not None:
            grid_size = len(maze_layout)
            offset = (grid_size * cell_size) / 2 - cell_size / 2
            for i in range(grid_size):
                for j in range(grid_size):
                    if maze_layout[i][j] == 1:
                        # 墙的世界坐标
                        wx = j * cell_size - offset
                        wy = offset - i * cell_size
                        # 转换到图像坐标
                        px = int(self.map_center[0] + wx * self.map_scale)
                        py = int(self.map_center[1] - wy * self.map_scale)
                        # 绘制墙块（深灰色，带边框）
                        half_cell = int(cell_size * self.map_scale / 2)
                        cv2.rectangle(map_img,
                                    (px - half_cell, py - half_cell),
                                    (px + half_cell, py + half_cell),
                                    (80, 80, 80), -1)
                        cv2.rectangle(map_img,
                                    (px - half_cell, py - half_cell),
                                    (px + half_cell, py + half_cell),
                                    (60, 60, 60), 1)

        # 绘制地图点（稀疏特征点）- 统一用橙色，稍大
        for i, pt in enumerate(self.map_points):
            px = int(self.map_center[0] + pt[0] * self.map_scale)
            py = int(self.map_center[1] - pt[1] * self.map_scale)
            if 0 <= px < self.map_size and 0 <= py < self.map_size:
                cv2.circle(map_img, (px, py), 2, (0, 140, 255), -1)

        # 绘制轨迹（深蓝色细线）
        traj_list = list(self.trajectory)
        for i in range(1, len(traj_list)):
            p1 = traj_list[i - 1]
            p2 = traj_list[i]
            x1 = int(self.map_center[0] + p1[0] * self.map_scale)
            y1 = int(self.map_center[1] - p1[1] * self.map_scale)
            x2 = int(self.map_center[0] + p2[0] * self.map_scale)
            y2 = int(self.map_center[1] - p2[1] * self.map_scale)
            if 0 <= x1 < self.map_size and 0 <= y1 < self.map_size and \
               0 <= x2 < self.map_size and 0 <= y2 < self.map_size:
                cv2.line(map_img, (x1, y1), (x2, y2), (180, 100, 30), 1)

        # 绘制起点（绿色圆圈）
        if start_pos is not None:
            sx = int(self.map_center[0] + start_pos[0] * self.map_scale)
            sy = int(self.map_center[1] - start_pos[1] * self.map_scale)
            if 0 <= sx < self.map_size and 0 <= sy < self.map_size:
                cv2.circle(map_img, (sx, sy), 8, (0, 180, 0), -1)
                cv2.circle(map_img, (sx, sy), 8, (0, 120, 0), 2)
                cv2.putText(map_img, "S", (sx - 5, sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # 绘制终点（红色圆圈）
        if goal_pos is not None:
            gx = int(self.map_center[0] + goal_pos[0] * self.map_scale)
            gy = int(self.map_center[1] - goal_pos[1] * self.map_scale)
            if 0 <= gx < self.map_size and 0 <= gy < self.map_size:
                cv2.circle(map_img, (gx, gy), 8, (0, 0, 220), -1)
                cv2.circle(map_img, (gx, gy), 8, (0, 0, 160), 2)
                cv2.putText(map_img, "G", (gx - 5, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # 绘制关键帧位置（白色小圆点）
        for kf_pos, kf_yaw in self.keyframe_poses:
            kx = int(self.map_center[0] + kf_pos[0] * self.map_scale)
            ky = int(self.map_center[1] - kf_pos[1] * self.map_scale)
            if 0 <= kx < self.map_size and 0 <= ky < self.map_size:
                cv2.circle(map_img, (kx, ky), 3, (255, 255, 255), -1)
                cv2.circle(map_img, (kx, ky), 3, (180, 180, 180), 1)

        # 绘制当前位置（蓝色圆点，带白色边框和朝向箭头）
        if len(traj_list) > 0:
            curr = traj_list[-1]
            cx = int(self.map_center[0] + curr[0] * self.map_scale)
            cy = int(self.map_center[1] - curr[1] * self.map_scale)
            if 0 <= cx < self.map_size and 0 <= cy < self.map_size:
                # 外圈白色
                cv2.circle(map_img, (cx, cy), 10, (255, 255, 255), -1)
                # 内圈蓝色
                cv2.circle(map_img, (cx, cy), 7, (220, 80, 30), -1)
                # 朝向箭头
                arrow_len = 18
                ax = int(cx + arrow_len * np.cos(self.orientation))
                ay = int(cy - arrow_len * np.sin(self.orientation))
                cv2.line(map_img, (cx, cy), (ax, ay), (0, 0, 180), 2)
                cv2.circle(map_img, (ax, ay), 3, (0, 0, 180), -1)

        # 添加信息面板（底部黑色半透明条）
        panel_height = 70
        overlay = map_img.copy()
        cv2.rectangle(overlay, (0, self.map_size - panel_height), (self.map_size, self.map_size), (40, 40, 40), -1)
        map_img = cv2.addWeighted(overlay, 0.85, map_img, 0.15, 0)

        # 图例文字（白色，放底部）
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_base = self.map_size - panel_height + 20
        cv2.putText(map_img, "Sparse Feature Map", (10, y_base), font, 0.55, (255, 255, 255), 1)
        cv2.putText(map_img, f"Map Points: {len(self.map_points)}  |  Trajectory: {len(traj_list)}  |  Keyframes: {len(self.keyframe_poses)}",
                    (10, y_base + 25), font, 0.45, (200, 200, 200), 1)
        cv2.putText(map_img, f"Position: ({self.position[0]:.2f}, {self.position[1]:.2f})  Yaw: {np.degrees(self.orientation):.1f} deg",
                    (10, y_base + 45), font, 0.4, (180, 180, 180), 1)

        # 右上角小图例
        legend_x = self.map_size - 100
        legend_y = 10
        cv2.circle(map_img, (legend_x + 8, legend_y + 8), 4, (0, 180, 0), -1)
        cv2.putText(map_img, "Start", (legend_x + 18, legend_y + 12), font, 0.4, (80, 80, 80), 1)
        cv2.circle(map_img, (legend_x + 8, legend_y + 28), 4, (0, 0, 220), -1)
        cv2.putText(map_img, "Goal", (legend_x + 18, legend_y + 32), font, 0.4, (80, 80, 80), 1)
        cv2.circle(map_img, (legend_x + 8, legend_y + 48), 3, (220, 80, 30), -1)
        cv2.putText(map_img, "Robot", (legend_x + 18, legend_y + 52), font, 0.4, (80, 80, 80), 1)

        return map_img

    def get_pose(self):
        """
        获取当前位姿 [x, y, yaw]
        """
        return np.array([self.position[0], self.position[1], self.orientation])

    def get_trajectory(self):
        """
        获取轨迹
        """
        return list(self.trajectory)

    def get_map_points(self):
        """
        获取地图点
        """
        return self.map_points.copy()

    def reset(self):
        """
        重置SLAM状态
        """
        self.position = np.array([0.0, 0.0, 0.0])
        self.orientation = 0.0
        self.trajectory.clear()
        self.trajectory.append(self.position.copy())
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.frame_count = 0
        self.scale_initialized = False
        self.map_points = []
        self.map_colors = []
        self.keyframe_poses = []
