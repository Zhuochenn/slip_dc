#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from functools import partial
import os
import sys
import onnxruntime as ort

# ===== Import utils from user code =====
script_dir = os.path.dirname(os.path.realpath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
from utils import find_marker, find_marker_centers, plot_marker_delta, refresh_dir

# ===== EfficientSAM-Tiny ONNX Interface =====
class EfficientSAMONNX:
    def __init__(self, model_path, device='cuda'):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)

    def __call__(self, image, points):
        """
        Runs EfficientSAM-Tiny ONNX on the input RGB (uint8) image for each point prompt,
        and returns a single combined binary mask at the original image resolution.
        """
        orig_shape = image.shape[:2]
        input_size = 512  # for EfficientSAM-Tiny, adjust if using another size

        img_resized = cv2.resize(image, (input_size, input_size))
        img_norm = img_resized.astype(np.float32) / 255.0
        img_trans = np.transpose(img_norm, (2, 0, 1))[None, :]  # (1,3,512,512)

        # Normalize points to [0,1]
        norm_points = []
        for pt in points:
            x_norm = pt[0] / orig_shape[1]
            y_norm = pt[1] / orig_shape[0]
            norm_points.append([x_norm, y_norm])
        norm_points = np.array(norm_points, dtype=np.float32)
        if len(norm_points) == 0:
            norm_points = np.array([[0.5, 0.5]], dtype=np.float32)

        masks = []
        for pt in norm_points:
            coords_input = np.array([[[[pt[0], pt[1]]]]], dtype=np.float32)   # (1,1,1,2)
            labels_input = np.ones((1, 1, 1), dtype=np.float32)              # (1,1,1)
            input_dict = {
                'batched_images': img_trans,
                'batched_point_coords': coords_input,
                'batched_point_labels': labels_input
            }
            outputs = self.session.run(None, input_dict)
            # outputs[0] shape == (1, 1, 3, 512, 512)
            # Use the middle channel [1] for mask
            mask = outputs[0][0, 0, 1]  # (512,512)
            masks.append(mask)

        mask_full = np.max(np.stack(masks, axis=0), axis=0)  # (512,512)
        mask_bin = (mask_full > 0.5).astype(np.uint8)        # (512,512)
        mask_resized = cv2.resize(mask_bin, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)  # (H, W)
        return mask_resized

def main():
    # ROS params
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
    efficient_sam_onnx = rospy.get_param('~efficient_sam_onnx', '/home/zhuo/catkin_ws/src/slip_dc/weights/efficient_sam_vitt.onnx')

    providers = ort.get_available_providers()
    sam_device = 'cuda' if 'CUDAExecutionProvider' in providers else 'cpu'

    bridge = CvBridge()
    raw_pub = rospy.Publisher('/gelsight_op', Image, queue_size=1)
    plot_pub = rospy.Publisher('/gelsight_op_arrow', Image, queue_size=1)
    mask_pub = rospy.Publisher('/gelsight_op_mask', Image, queue_size=1)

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

    # --- Load EfficientSAM ONNX ---
    rospy.loginfo(f"Loading EfficientSAM-Tiny ONNX on {sam_device}")
    efficient_sam = EfficientSAMONNX(efficient_sam_onnx, device=sam_device)
    rospy.loginfo(f"EfficientSAM-Tiny ONNX loaded!")

    img_cnt = 0
    ret, ref_img = stream.read()
    if not ret:
        rospy.logerr('Initial camera image failed to grab.')
        sys.exit(1)
    rospy.loginfo('Initial camera image captured successfully.')

    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    ref_marker = calib_find_marker(ref_img)
    p0 = np.array(find_marker_centers(ref_marker), dtype=np.float32)

    rate = rospy.Rate(30)
    rospy.loginfo("Gelsight tracking with EfficientSAM-Tiny ONNX started.")

    while not rospy.is_shutdown():
        ret, track_img = stream.read()
        if not ret:
            rospy.logwarn('Failed to get frame from camera.')
            rate.sleep()
            continue

        # --- Optical flow marker tracking --- 
        track_gray = cv2.cvtColor(track_img, cv2.COLOR_BGR2GRAY)
        p1, st, err = cv2.calcOpticalFlowPyrLK(ref_gray, track_gray, p0, None)
        st = st.reshape(-1)
        kpt0 = p0[st == 1]
        kpt1 = p1[st == 1]
        np.savetxt(os.path.join(output_dir, "%04d.txt" % img_cnt),
                   np.hstack((kpt0, kpt1 - kpt0)), fmt="%.4f")
        img_cnt += 1

        # --- EfficientSAM segmentation: pass marker points as XY prompts ---
        img_rgb = cv2.cvtColor(track_img, cv2.COLOR_BGR2RGB)
        marker_mask = efficient_sam(img_rgb, kpt1)

        # Overlay: green where mask is true
        mask_overlay = track_img.copy()
        mask = marker_mask.astype(bool)
        # Defensive check for mask shape
        if mask.shape != mask_overlay.shape[:2]:
            rospy.logerr(f"Shape mismatch: mask shape {mask.shape}, overlay image shape {mask_overlay.shape[:2]}")
            continue  # Skip this frame to avoid crashing

        # Overlay green color on mask regions
        mask_overlay[mask] = (0, 255, 0)

        plot_img = plot_marker_delta(track_img, kpt1, kpt1 - kpt0, scale=6, arrow_color=(0, 0, 255))

        try:
            raw_msg = bridge.cv2_to_imgmsg(track_img, encoding='bgr8')
            raw_pub.publish(raw_msg)
            plot_msg = bridge.cv2_to_imgmsg(plot_img, encoding='bgr8')
            plot_pub.publish(plot_msg)
            mask_msg = bridge.cv2_to_imgmsg(mask_overlay, encoding='bgr8')
            mask_pub.publish(mask_msg)
        except Exception as e:
            rospy.logerr(f"Failed to publish image: {e}")

        # === Local OpenCV window display ===
        cv2.imshow('Raw camera image', track_img)
        cv2.imshow('Tracked marker overlay', plot_img)
        cv2.imshow('Mask overlay', mask_overlay)
        # Hit ESC in any window to quit
        key = cv2.waitKey(1)
        if key == 27:  # ESC pressed
            rospy.loginfo("ESC pressed, exiting!")
            break

        rate.sleep()

    stream.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    rospy.init_node('gelsight_marker_tracking_node')
    main()