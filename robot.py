"""
Desktop Robot RGB Version - PyBullet Simulation Model
Based on differential wheel chassis small desktop robot
Using URDF file loading
"""
import pybullet as p
import pybullet_data
import numpy as np
import os

class DesktopRobot:
    """
    Desktop robot simulation model
    Size reference: small desktop robot, chassis about 100mm x 100mm, wheelbase about 80mm
    """
    def __init__(self, start_pos=[0, 0, 0.05], start_ori=[0, 0, 0]):
        self.start_pos = start_pos
        self.start_ori = p.getQuaternionFromEuler(start_ori)
        
        # Robot size parameters (unit: meters) - must match URDF model
        self.chassis_length = 0.12
        self.chassis_width = 0.10
        self.chassis_height = 0.04
        self.wheel_radius = 0.025  # URDF: cylinder radius="0.025"
        self.wheel_width = 0.015   # URDF: cylinder length="0.015"
        self.wheel_base = 0.11     # URDF: left wheel Y=0.055, right wheel Y=-0.055, wheelbase=0.11
        self.axle_length = 0.09    # axle length
        
        # Camera parameters
        self.camera_width = 640
        self.camera_height = 480
        self.camera_fov = 60
        self.camera_aspect = self.camera_width / self.camera_height
        self.camera_near = 0.01
        self.camera_far = 10.0
        
        # Camera installation position (relative to robot center)
        self.camera_offset = [0.04, 0, 0.06]  # front, center, slightly higher
        self.camera_euler = [0, 0, 0]  # horizontal view (no pitch)
        
        # Maximum speed
        self.max_wheel_velocity = 120.0  # rad/s (was 50.0 - clipped nav's 120 rad/s, causing rotation failure)
        
        # URDF file path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.urdf_path = os.path.join(script_dir, "urdf", "desktop_robot.urdf")
        
        # Load robot
        self.robot_id = self._load_robot()
        
        # Get joint indices
        self._get_joint_indices()
        
        # Set wheel high friction coefficient (prevent slipping)
        # PyBullet default friction coefficient is too small, causing wheels to not effectively drive the robot
        self._set_wheel_friction()
        
    def _load_robot(self):
        """Load URDF robot model"""
        robot_id = p.loadURDF(
            self.urdf_path,
            basePosition=self.start_pos,
            baseOrientation=self.start_ori,
            useFixedBase=False
        )
        return robot_id
    
    def _set_wheel_friction(self):
        """Set wheel high friction coefficient"""
        # In PyBullet, link_index and joint_index are the same for continuous joints
        # But we need to set the friction coefficient of the wheel link, not the joint
        # Use -1 for base, positive numbers for links
        for joint_idx in [self.left_wheel_joint, self.right_wheel_joint]:
            if joint_idx is not None:
                # Get wheel link index (for continuous joints, link_index = joint_index)
                link_idx = joint_idx
                p.changeDynamics(
                    self.robot_id,
                    link_idx,
                    lateralFriction=50.0,  # 10.0 → 50.0 (v9 fix: LF=10 时原地转向打滑 yrate 仅 1.7°/s；LF=50 时原地转向 30+°/s)
                    spinningFriction=1.0,
                    restitution=0.0,
                    rollingFriction=0.01
                )
                print(f"[Robot] Set wheel friction: link={link_idx}, lateralFriction=50.0")
    
    def _get_joint_indices(self):
        """Get joint indices"""
        num_joints = p.getNumJoints(self.robot_id)
        self.left_wheel_joint = None
        self.right_wheel_joint = None
        
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            joint_name = joint_info[1].decode('utf-8')
            if joint_name == "left_wheel_joint":
                self.left_wheel_joint = i
            elif joint_name == "right_wheel_joint":
                self.right_wheel_joint = i
        
        if self.left_wheel_joint is None or self.right_wheel_joint is None:
            raise RuntimeError("Could not find wheel joints in URDF")
    
    def get_wheel_velocities(self):
        """
        Get actual wheel velocity feedback
        Returns: (left_velocity, right_velocity) rad/s
        """
        left_state = p.getJointState(self.robot_id, self.left_wheel_joint)
        right_state = p.getJointState(self.robot_id, self.right_wheel_joint)
        return left_state[1], right_state[1]
    
    def set_wheel_velocities(self, left_vel, right_vel, force=10.0):
        """
        Set wheel speed (rad/s)
        Using velocity control mode with configurable force.
        force: 最大力矩 (Nm)，默认 10.0，转弯时可增大到 50.0 以提高转向力
        注意：禁用 smooth_factor（原 0.1）—— 在高 lateralFriction=50 + 闭环路径跟踪
        控制器中，smooth_factor 引入相位滞后导致实际轮速剧烈震荡（GOTO_PURPLE 阶段
        实际 L 在 6~40 rad/s 之间跳变，target=20.5 → actual 38.8 → 6.5）。
        直接发送指令反而最稳定。
        """
        # 如果外部突然要求 0 速度但之前有较大速度，使用 5 帧 ramp-down 渐减速
        # 避免车体因惯性翻车
        if (left_vel == 0.0 and right_vel == 0.0 and
            hasattr(self, '_prev_left_vel') and hasattr(self, '_prev_right_vel')):
            prev_speed = max(abs(self._prev_left_vel), abs(self._prev_right_vel))
            if prev_speed > 5.0:
                # 5 帧线性 ramp-down
                n_ramp_frames = 5
                for i in range(n_ramp_frames):
                    factor = (n_ramp_frames - i) / float(n_ramp_frames)
                    step_l = self._prev_left_vel * factor
                    step_r = self._prev_right_vel * factor
                    p.setJointMotorControl2(
                        self.robot_id, self.left_wheel_joint,
                        p.VELOCITY_CONTROL, targetVelocity=step_l, force=force
                    )
                    p.setJointMotorControl2(
                        self.robot_id, self.right_wheel_joint,
                        p.VELOCITY_CONTROL, targetVelocity=step_r, force=force
                    )
                    p.stepSimulation()
                # 记录最终值
                self._prev_left_vel = 0.0
                self._prev_right_vel = 0.0
                return

        left_vel = np.clip(left_vel, -self.max_wheel_velocity, self.max_wheel_velocity)
        right_vel = np.clip(right_vel, -self.max_wheel_velocity, self.max_wheel_velocity)

        self._prev_left_vel = left_vel
        self._prev_right_vel = right_vel

        p.setJointMotorControl2(
            self.robot_id,
            self.left_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=left_vel,
            force=force
        )
        p.setJointMotorControl2(
            self.robot_id,
            self.right_wheel_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=right_vel,
            force=force
        )

        # Debug output: print once every 30 frames (avoid spam)
        if hasattr(self, '_debug_counter'):
            self._debug_counter += 1
        else:
            self._debug_counter = 0

        if self._debug_counter % 30 == 0:
            actual_left, actual_right = self.get_wheel_velocities()
            print(f"[Robot] Target wheel speed: left={left_vel:.1f}, right={right_vel:.1f}")
            print(f"[Robot] Actual wheel speed: left={actual_left:.1f}, right={actual_right:.1f}")
    
    def get_pose(self):
        """
        Get robot pose [x, y, yaw]
        """
        pos, ori = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(ori)
        return np.array([pos[0], pos[1], euler[2]])
    
    def get_camera_image(self):
        """
        Get camera RGB image and depth map
        Returns: rgb_image, depth_image
        """
        # Get robot current pose
        robot_pos, robot_ori = p.getBasePositionAndOrientation(self.robot_id)
        robot_rot = np.array(p.getMatrixFromQuaternion(robot_ori)).reshape(3, 3)
        
        # Calculate camera position in world coordinate system
        camera_pos = np.array(robot_pos) + robot_rot @ np.array(self.camera_offset)
        
        # Calculate camera target point and up direction
        camera_euler_world = p.getEulerFromQuaternion(robot_ori)
        yaw = camera_euler_world[2]
        pitch = np.radians(self.camera_euler[1])
        
        # Camera direction (front)
        forward = np.array([
            np.cos(yaw) * np.cos(pitch),
            np.sin(yaw) * np.cos(pitch),
            np.sin(pitch)
        ])
        target = camera_pos + forward
        
        # Up direction
        up = np.array([0, 0, 1])
        
        # Calculate view matrix and projection matrix
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=camera_pos.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up.tolist()
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=self.camera_fov,
            aspect=self.camera_aspect,
            nearVal=self.camera_near,
            farVal=self.camera_far
        )
        
        # Get image
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            self.camera_width,
            self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        # Convert format
        rgb_img = np.array(rgb_img, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        depth_img = np.array(depth_img, dtype=np.float32).reshape(height, width)
        
        # Convert depth to actual distance
        # PyBullet depth buffer convention:
        #   depth value 0 = near plane, 1 = far plane
        # Linearized distance: z = (2*near*far) / (far + near - depth*2*(far-near) + (far-near))
        # Simplified: z = (near*far) / (far - depth*(far-near))
        # Note: this is the standard PyBullet depth conversion
        depth_img = self.camera_far * self.camera_near / (self.camera_far - (self.camera_far - self.camera_near) * depth_img)

        # Sanity check: depth values should be within [near, far]
        # Replace invalid values with far plane distance (assume no obstacle)
        depth_img = np.where(depth_img < 0.05, self.camera_far, depth_img)
        depth_img = np.where(np.isnan(depth_img), self.camera_far, depth_img)
        depth_img = np.where(np.isinf(depth_img), self.camera_far, depth_img)

        return rgb_img, depth_img
    
    def reset(self, pos=None, ori=None):
        """Reset robot position"""
        if pos is None:
            pos = self.start_pos
        if ori is None:
            ori = self.start_ori
        else:
            ori = p.getQuaternionFromEuler(ori)
        
        p.resetBasePositionAndOrientation(self.robot_id, pos, ori)
        # Reset wheel speed
        self.set_wheel_velocities(0, 0)
