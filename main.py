"""
PyBullet 仿真主程序
桌面机器人迷宫导航 + 单目视觉SLAM + 拓扑语义地图
"""
import pybullet as p
import pybullet_data
import numpy as np
import cv2
import time

from robot import DesktopRobot
from maze_env import MazeEnvironment
from visual_slam import MonocularSLAM
from navigation import TopoNavigator
from llm_planner import LLMPlanner
from task_executor import TaskExecutor


def main():
    """主函数"""
    # 连接到PyBullet GUI
    physics_client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # 设置相机视角
    p.resetDebugVisualizerCamera(
        cameraDistance=4.0,
        cameraYaw=0,
        cameraPitch=-60,
        cameraTargetPosition=[0, 0, 0]
    )
    
    # 创建迷宫环境
    print("Creating maze environment...")
    env = MazeEnvironment(maze_size=4.0, wall_height=0.3)
    
    # 创建机器人
    print("Creating robot...")
    start_pos = env.get_start_position()
    robot = DesktopRobot(start_pos=start_pos, start_ori=[0, 0, 0])
    
    # 创建SLAM系统
    print("Initializing SLAM system...")
    slam = MonocularSLAM()
    
    # 创建拓扑语义导航器（传入已知地图，自动构建拓扑图）
    print("Initializing topological navigation system...")
    navigator = TopoNavigator(
        env.get_maze_layout(),
        env.get_cell_size(),
        wheel_radius=robot.wheel_radius,
        wheel_base=robot.wheel_base,
        waypoints=env.get_all_waypoints()
    )
    
    # 获取拓扑地图实例
    topo_map = navigator.get_topo_map()
    
    # 提示用户输入自然语言导航指令
    print("\nAvailable waypoints:")
    for color, wp in env.get_all_waypoints().items():
        print(f"  {wp['name']} ({color}): grid {wp['grid_pos']}")

    instruction = input("\n请输入导航指令（如：先到蓝点，停留3秒，再到紫点，转2圈，最后到红点）: ")

    planner = LLMPlanner(env.get_all_waypoints())
    tasks = planner.plan_tasks(instruction)

    print(f"\nPlanned {len(tasks)} tasks:")
    for i, task in enumerate(tasks):
        print(f"  {i+1}. {task}")

    executor = TaskExecutor(navigator, robot, env)
    executor.set_tasks(tasks)
    
    # 仿真参数
    dt = 1.0 / 60.0  # 60Hz
    p.setTimeStep(dt)
    
    # 运行标志
    running = True
    paused = False
    
    # 创建显示窗口
    cv2.namedWindow("Robot Camera", cv2.WINDOW_NORMAL)
    cv2.namedWindow("SLAM Visualization", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Topological Map", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Topological Map", 800, 800)

    print("\nControls:")
    print("  P - Pause/Resume")
    print("  R - Reset simulation")
    print("  Q/Esc - Quit")
    print("\nStarting simulation...")

    try:
        while running:
            # 处理键盘输入
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q or Esc
                running = False
                break
            elif key == ord('p'):  # Pause
                paused = not paused
                print("Paused" if paused else "Resumed")
            elif key == ord('r'):  # Reset
                print("Resetting simulation...")
                robot.reset(start_pos, [0, 0, 0])
                slam.reset()
                navigator.reset()
                executor.reset()
                continue

            if paused:
                time.sleep(0.01)
                continue

            # 获取机器人位姿
            current_pose = robot.get_pose()
            current_pos = current_pose[:2]
            current_yaw = current_pose[2]

            # 获取相机图像
            rgb_image, depth_image = robot.get_camera_image()

            # SLAM处理
            slam_image = slam.process_frame(rgb_image, current_pose)

            # 从深度图获取障碍物观测（用于局部避障）
            depth_obs = None
            if depth_image is not None:
                h, w = depth_image.shape
                # 分左/中/右三个区域检测障碍物
                left_region = depth_image[:, :w//3]
                center_region = depth_image[:, w//3:2*w//3]
                right_region = depth_image[:, 2*w//3:]
                
                left_min = np.min(left_region[left_region > 0]) if np.any(left_region > 0) else 10.0
                center_min = np.min(center_region[center_region > 0]) if np.any(center_region > 0) else 10.0
                right_min = np.min(right_region[right_region > 0]) if np.any(right_region > 0) else 10.0
                
                depth_obs = {
                    'front': center_min < 0.5,
                    'left': left_min < 0.5,
                    'right': right_min < 0.5,
                    'front_dist': center_min,
                    'left_dist': left_min,
                    'right_dist': right_min
                }

            # 导航控制（通过任务执行器管理）
            if not executor.is_all_done():
                left_vel, right_vel = executor.update(current_pose, dt, depth_obs)
                robot.set_wheel_velocities(left_vel, right_vel)
            else:
                robot.set_wheel_velocities(0, 0)
                print("All tasks completed!")
                running = False
                break

            # 显示相机图像
            camera_display = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            cv2.imshow("Robot Camera", camera_display)

            # 显示SLAM可视化
            slam_display = cv2.cvtColor(slam_image, cv2.COLOR_RGB2BGR)
            status_text = executor.get_status_text()
            cv2.putText(slam_display, status_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("SLAM Visualization", slam_display)

            # 显示拓扑语义地图（从导航器获取真实拓扑图）
            path_nodes = navigator.get_path_nodes()
            current_goal = executor.get_current_goal()
            topo_vis = topo_map.get_visualization(
                current_pos=current_pos,
                goal_pos=current_goal,
                path=path_nodes,
                waypoints=env.get_all_waypoints()
            )
            cv2.imshow("Topological Map", topo_vis)

            # 步进仿真
            p.stepSimulation()

            # 控制帧率
            time.sleep(dt)
            
    except KeyboardInterrupt:
        print("\nUser interrupted")
    finally:
        # 保存最终拓扑地图
        print("\nSaving final topological map...")
        path_nodes = navigator.get_path_nodes()
        final_map = topo_map.get_visualization(
            current_pos=current_pos if 'current_pos' in locals() else None,
            goal_pos=executor.get_current_goal() if 'executor' in locals() else None,
            path=path_nodes,
            waypoints=env.get_all_waypoints() if 'env' in locals() else None
        )
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        map_path = os.path.join(script_dir, "topo_final_map.png")
        cv2.imwrite(map_path, final_map)
        print(f"Final topological map saved to: {map_path}")
        
        # 打印拓扑地图信息
        print(topo_map.to_text_description())
        
        # 打印导航统计
        info = navigator.get_exploration_info()
        print(f"\nNavigation statistics:")
        print(f"  Total distance: {info['total_distance']:.2f}m")
        print(f"  Steps: {info['steps']}")
        print(f"  Path length: {info['path_length']} waypoints")
        
        # 保存拓扑地图JSON（供LLM使用）
        json_path = os.path.join(script_dir, "topo_map.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            f.write(topo_map.to_json())
        print(f"Topological map JSON saved to: {json_path}")

        # 清理
        cv2.destroyAllWindows()
        try:
            p.disconnect()
        except:
            pass
        print("Simulation ended")


if __name__ == "__main__":
    main()
