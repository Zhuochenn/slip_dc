#!/usr/bin/env python3

import rospy
import cv2
import time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class GelsightPublisher:
    def __init__(self, src=0, fail_max=10):
        self.src = src
        self.fail_max = fail_max
        self.video = self._open_capture()
        self.bridge = CvBridge()
        self.pub = rospy.Publisher('/gelsight_data', Image, queue_size=1)

    def _open_capture(self):
        """
        Attempts to open the video capture device.
        """
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {self.src}")
        rospy.loginfo(f"Opened video source: {self.src}")
        return cap

    def _reopen(self):
        """
        Closes and reopens the camera if repeated failures occur.
        """
        try:
            self.video.release()
        except Exception:
            pass
        time.sleep(0.5)
        self.video = self._open_capture()

    def spin(self):
        """
        Main loop to grab frames, resize to 640x480, convert to ROS Image, stamp, and publish.
        """
        fail_count = 0
        rate = rospy.Rate(30)  # 30 Hz publishing rate
        while not rospy.is_shutdown():
            try:
                ret, frame = self.video.read()
            except cv2.error as e:
                rospy.logwarn(f"cv2 error: {e}, trying to reopen camera...")
                fail_count += 1
                if fail_count >= self.fail_max:
                    rospy.logerr(f"{self.fail_max} consecutive failures, reopening camera...")
                    self._reopen()
                    fail_count = 0
                continue

            if not ret or frame is None or getattr(frame, "size", 1) == 0:
                rospy.logwarn("Failed to capture frame, trying to reopen camera...")
                fail_count += 1
                if fail_count >= self.fail_max:
                    rospy.logerr(f"{self.fail_max} consecutive failures, reopening camera...")
                    self._reopen()
                    fail_count = 0
                continue

            fail_count = 0  # reset on success

            try:
                # ------------------ Resize step: ensure 640x480 output -------------------
                frame_resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
                # -------------------------------------------------------------------------

                # Convert OpenCV image to ROS Image message
                msg = self.bridge.cv2_to_imgmsg(frame_resized, encoding="bgr8")
                # Add a precise ROS timestamp to the header
                msg.header.stamp = rospy.Time.now()
            except Exception as e:
                rospy.logwarn(f"cv_bridge conversion failed: {e}")
                continue

            # Publish the stamped Image message
            self.pub.publish(msg)
            rate.sleep()

if __name__ == "__main__":
    rospy.init_node("gelsight")
    src = rospy.get_param("~cam_port", 0)  # Camera index parameter (default 0)
    publisher = GelsightPublisher(src)
    publisher.spin()