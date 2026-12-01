# crazy_taxi_launch.py  (repo root, next to camera.py and yolo_sub.py)
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

REPO_DIR = os.path.dirname(os.path.realpath(__file__))


def generate_launch_description():
    return LaunchDescription([
        # Set run_camera:=false on a machine with no Pi/camera
        DeclareLaunchArgument('run_camera', default_value='true'),
        # Set run_yolo:=false on the Pi if inference runs on another machine
        DeclareLaunchArgument('run_yolo', default_value='true'),

        # Partner's camera publisher
        ExecuteProcess(
            cmd=['python3', '-u', os.path.join(REPO_DIR, 'camera.py')],
            name='camera_node',
            output='screen',
            condition=IfCondition(LaunchConfiguration('run_camera')),
        ),

        # YOLO subscriber / inference node
        ExecuteProcess(
            cmd=['python3', '-u', os.path.join(REPO_DIR, 'yolo_sub.py')],
            name='yolo_sub_node',
            output='screen',
            condition=IfCondition(LaunchConfiguration('run_yolo')),
        ),
    ])