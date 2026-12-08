from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='vision_yolo',
            executable='yolo_detector_node',
            name='yolo_detector_node',
            output='screen',
            parameters=[{
                'conf_thres': 0.5,
                'nms_thres': 0.45,
                'ball_diameter': 0.040,
                'diameter_scale': 1.0,
                'num_threads': 4,
            }],
        ),
    ])
