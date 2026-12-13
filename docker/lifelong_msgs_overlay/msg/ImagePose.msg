# Copied from BerkeleyAutomation/legs_ros_ws (lifelong_msgs/msg/ImagePose.msg).
# Differs from the copy in this repo: `img` is a CompressedImage, which is what
# l3gs/L3GS_trainer.py decodes with CvBridge.compressed_imgmsg_to_cv2().
geometry_msgs/Pose pose
sensor_msgs/CompressedImage img
sensor_msgs/Image depth
uint32 w
uint32 h
float32 fl_x
float32 fl_y
float32 cx
float32 cy
float32 k1
float32 k2
float32 k3
string camera_model
