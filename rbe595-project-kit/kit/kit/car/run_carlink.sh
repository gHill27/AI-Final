#!/bin/bash
# Starts carlink.py as root with ROS 2 sourced. kit/link.py runs it over SSH:
#   sudo -n SSH_CLIENT="$SSH_CLIENT" bash ~/rbe595/car/run_carlink.sh --port P ...
# Root, because the car's own ROS nodes run as root, and a non-root process
# discovers them but receives none of their data (measured on racer-1-1).
source /opt/ros/jazzy/setup.bash
source /opt/aws/deepracer/lib/setup.bash
cd "$(dirname "$0")"
exec python3 -u carlink.py "$@"
