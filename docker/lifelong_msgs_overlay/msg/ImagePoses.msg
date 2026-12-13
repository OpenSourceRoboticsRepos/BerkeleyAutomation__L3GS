# Copied from BerkeleyAutomation/legs_ros_ws (lifelong_msgs/msg/ImagePoses.msg).
# The extra fields are read by TricamTrainerNode in l3gs/L3GS_trainer.py
# (the default, since Trainer.multicam = True).
lifelong_msgs/ImagePose[] image_poses
float64[] points
float64[] colors
int64[] mask_idxs
float64[] prev_poses
bool got_prev_poses
