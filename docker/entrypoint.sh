#!/bin/bash
# Sources ROS 2 Humble and the lifelong_msgs overlay, then runs the command.
set -e
source /opt/ros/humble/setup.bash
source /opt/ros_ws/install/setup.bash
exec "$@"
