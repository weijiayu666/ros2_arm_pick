from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='vision_pkg',
            executable='ball_detector_node',
            name='ball_detector_node',
            output='screen',
        ),
    ])
