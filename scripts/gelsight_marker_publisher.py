#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

def find_marker(
    frame,
    morphop_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    morphclose_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    dilate_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    mask_range=(150, 255), min_value=70,
    morphop_iter=1, morphclose_iter=1, dilate_iter=1, white_color=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    img_lblur = cv2.GaussianBlur(gray, (15, 15), 5)
    im_blur_sub = img_lblur - gray + 128
    blur_mask = np.logical_and(im_blur_sub >= mask_range[0], im_blur_sub <= mask_range[1])
    value = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[..., -1]
    value_mask = value < min_value
    mask = np.logical_or(blur_mask, value_mask)
    mask255 = np.array(255 * mask, dtype=np.uint8)
    mask255_op = cv2.morphologyEx(mask255, cv2.MORPH_OPEN, morphop_kernel, iterations=morphop_iter)
    if dilate_iter > 0:
        dilate_mask = cv2.dilate(mask255_op, dilate_kernel, iterations=dilate_iter)
    else:
        dilate_mask = mask255_op
    morph_close = cv2.morphologyEx(dilate_mask, cv2.MORPH_CLOSE, morphclose_kernel, iterations=morphclose_iter)
    return morph_close

def main():
    rospy.init_node("gelsight_marker")
    bridge = CvBridge()
    raw_pub = rospy.Publisher("/gelsight_raw", Image, queue_size=1)
    marker_pub = rospy.Publisher("/gelsight_marker", Image, queue_size=1)
    rate = rospy.Rate(30)  # 30Hz

    cam = cv2.VideoCapture(4)
    if not cam.isOpened():
        rospy.logerr("Cannot open camera")
        return

    rospy.loginfo("Gelsight camera node started. Publishing to /gelsight_raw and /gelsight_marker.")
    while not rospy.is_shutdown():
        ret, frame = cam.read()
        if not ret:
            rospy.logwarn("Failed to grab frame from camera")
            rate.sleep()
            continue
        # Frame is BGR from OpenCV; convert to RGB for processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        marker_mask = find_marker(frame_rgb)

        # Publish raw image
        try:
            raw_msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            raw_pub.publish(raw_msg)
        except Exception as e:
            rospy.logerr("Failed to publish raw image: {}".format(e))

        # Publish mask image
        try:
            marker_msg = bridge.cv2_to_imgmsg(marker_mask, encoding="mono8")
            marker_pub.publish(marker_msg)
        except Exception as e:
            rospy.logerr("Failed to publish marker image: {}".format(e))

        rate.sleep()

    cam.release()
    rospy.loginfo("Shutting down gelsight camera node.")

if __name__ == '__main__':
    main()