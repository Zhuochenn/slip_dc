#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from functools import partial
import os
import sys

script_dir = os.path.dirname(os.path.realpath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from utils import find_marker, find_marker_centers, plot_marker_delta, refresh_dir

def main():
    # Match argument defaults with your original script
    cam_id = rospy.get_param('~cam_id', 4)
    output_dir = rospy.get_param('~output_dir', 'marker_shift')
    winSize = tuple(rospy.get_param('~winSize', [15, 15]))
    maxLevel = rospy.get_param('~maxLevel', 2)
    morphop_size = rospy.get_param('~morphop_size', 5)
    morphop_iter = rospy.get_param('~morphop_iter', 1)
    morphclose_size = rospy.get_param('~morphclose_size', 5)
    morphclose_iter = rospy.get_param('~morphclose_iter', 1)
    dilate_size = rospy.get_param('~dilate_size', 3)
    dilate_iter = rospy.get_param('~dilate_iter', 0)
    marker_range = rospy.get_param('~marker_range', [145, 255])
    value_threshold = rospy.get_param('~value_threshold', 90)

    bridge = CvBridge()
    raw_pub = rospy.Publisher('/gelsight_op/raw', Image, queue_size=1)
    plot_pub = rospy.Publisher('/gelsight_op/arrow', Image, queue_size=1)

    rospy.loginfo("Opening camera {}".format(cam_id))
    stream = cv2.VideoCapture(cam_id)
    if not stream.isOpened():
        rospy.logerr(f"Camera {cam_id} could not be opened.")
        sys.exit(1)

    refresh_dir(output_dir)

    calib_find_marker = partial(
        find_marker,
        morphop_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphop_size, morphop_size)),
        morphclose_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphclose_size, morphclose_size)),
        dilate_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size)),
        mask_range=marker_range,
        min_value=value_threshold,
        morphop_iter=morphop_iter,
        morphclose_iter=morphclose_iter,
        dilate_iter=dilate_iter
    )
    track_func = partial(
        cv2.calcOpticalFlowPyrLK,
        winSize=winSize,
        maxLevel=maxLevel,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )

    img_cnt = 0
    ret, ref_img = stream.read()
    if not ret:
        rospy.logerr('Initial camera image failed to grab.')
        sys.exit(1)
    # Use BGR2GRAY just like in the script
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    ref_marker = calib_find_marker(ref_img)
    p0 = np.array(find_marker_centers(ref_marker), dtype=np.float32)

    # No updating reference or points inside the while loop!
    rate = rospy.Rate(30)
    rospy.loginfo("Gelsight tracking started.")

    while not rospy.is_shutdown():
        ret, track_img = stream.read()
        if not ret:
            rospy.logwarn('Failed to get frame from camera.')
            rate.sleep()
            continue

        try:
            # Send out the raw image as BGR (Opencv convention)
            raw_msg = bridge.cv2_to_imgmsg(track_img, encoding='bgr8')
            raw_pub.publish(raw_msg)
        except Exception as e:
            rospy.logerr(f"Failed to publish raw image: {e}")

        track_gray = cv2.cvtColor(track_img, cv2.COLOR_BGR2GRAY)
        p1, st, err = cv2.calcOpticalFlowPyrLK(ref_gray, track_gray, p0, None)
        st = st.reshape(-1)
        kpt0 = p0[st == 1]
        kpt1 = p1[st == 1]
        res = np.hstack((kpt0, kpt1 - kpt0))
        # np.savetxt(os.path.join(output_dir, "%04d.txt" % img_cnt), res, fmt="%.4f")
        img_cnt += 1

        plot_img = plot_marker_delta(track_img, kpt1, kpt1 - kpt0, scale=6, arrow_color=(0, 0, 255))

        try:
            plot_msg = bridge.cv2_to_imgmsg(plot_img, encoding='bgr8')
            plot_pub.publish(plot_msg)
        except Exception as e:
            rospy.logerr(f"Failed to publish plot image: {e}")

        # (Optional: for debugging)
        # cv2.imshow('gelsight_demo', plot_img)
        # key = cv2.waitKey(1)
        # if key == 27:
        #     break

        rate.sleep()

    stream.release()

if __name__ == '__main__':
    rospy.init_node('gelsight_marker_tracking_node')
    main()