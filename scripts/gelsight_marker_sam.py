#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from functools import partial
import os
import sys

# ===== Import utils from user code =====
script_dir = os.path.dirname(os.path.realpath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
from utils import find_marker, find_marker_centers, plot_marker_delta, refresh_dir

# ------- EfficientSAM imports --------
import torch
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt

def marker_mask_from_corners(frame_bgr, model, marker_centers, box_length=15, device='cuda'):
    if len(marker_centers) == 0:
        h, w = frame_bgr.shape[:2]
        return np.zeros((h, w), dtype=np.uint8)
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor_img = torch.from_numpy(frame_rgb.transpose(2,0,1)).float().unsqueeze(0) / 255.
    tensor_img = tensor_img.to(device)

    input_boxes = []
    for cx, cy in marker_centers:
        x1 = max(int(cx - box_length), 0)
        y1 = max(int(cy - box_length), 0)
        x2 = min(int(cx + box_length), w-1)
        y2 = min(int(cy + box_length), h-1)
        input_boxes.append([x1, y1, x2, y2])
    input_boxes = torch.tensor([input_boxes], dtype=torch.int32, device=device)  # [1,N,4]

    num_queries = len(input_boxes[0])
    input_labels_in = torch.tensor([2,3], dtype=torch.int32)[None,None].repeat(1, num_queries, 1).to(device)
    input_points_in = input_boxes.view(1, num_queries, 2, 2)

    with torch.no_grad():
        pred_logits, _ = model(tensor_img, input_points_in, input_labels_in)

    mask_segs = (pred_logits >= 0).cpu().numpy()[0,:,0,:,:]  # shape [N,H,W]
    mask = np.zeros((h, w), dtype=bool)
    for seg in mask_segs:
        mask = np.logical_or(mask, seg)
    mask = (mask * 255).astype(np.uint8)
    return mask

def main():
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
    box_length = rospy.get_param('~box_length', 15)
    sam_device = rospy.get_param('~sam_device', 'cuda')  # efficiently sam device
    mask_resize_size = rospy.get_param('~mask_resize_size', 224)  # always 224x224 for EfficientSAM

    bridge = CvBridge()
    raw_pub = rospy.Publisher('/gelsight_op/raw', Image, queue_size=1)
    plot_pub = rospy.Publisher('/gelsight_op/arrow', Image, queue_size=1)
    mask_pub = rospy.Publisher('/gelsight_op/mask', Image, queue_size=1)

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

    # --- EfficientSAM model ---
    rospy.loginfo("Loading EfficientSAM model on {}...".format(sam_device))
    model = build_efficient_sam_vitt().to(sam_device).eval()

    img_cnt = 0
    ret, ref_img = stream.read()
    if not ret:
        rospy.logerr('Initial camera image failed to grab.')
        sys.exit(1)
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    ref_marker = calib_find_marker(ref_img)
    p0 = np.array(find_marker_centers(ref_marker), dtype=np.float32)

    rate = rospy.Rate(30)
    rospy.loginfo("Gelsight tracking started.")

    while not rospy.is_shutdown():
        ret, track_img = stream.read()
        if not ret:
            rospy.logwarn('Failed to get frame from camera.')
            rate.sleep()
            continue

        # ---- 1. Optical flow on original size
        track_gray = cv2.cvtColor(track_img, cv2.COLOR_BGR2GRAY)
        p1, st, err = cv2.calcOpticalFlowPyrLK(ref_gray, track_gray, p0, None)
        st = st.reshape(-1)
        kpt0 = p0[st == 1]
        kpt1 = p1[st == 1]
        deltas = kpt1 - kpt0

        # ---- 2. Resize image & points for EfficientSAM
        h, w = track_img.shape[:2]
        target_size = mask_resize_size
        track_img_small = cv2.resize(track_img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        scale_x = target_size / float(w)
        scale_y = target_size / float(h)
        kpt1_small = np.stack([kpt1[:,0]*scale_x, kpt1[:,1]*scale_y], axis=1)

        # ---- 3. EfficientSAM on small
        marker_mask_small = marker_mask_from_corners(
            track_img_small,
            model,
            kpt1_small,
            box_length=int(box_length * scale_x),  # scale box
            device=sam_device
        )
        # ---- 4. Resize EfficientSAM mask back to original for output
        marker_mask = cv2.resize(marker_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

        # ---- 5. Arrow overlay always at camera/original size
        plot_img = plot_marker_delta(track_img, kpt1, deltas, scale=6, arrow_color=(0, 0, 255))

        try:
            raw_pub.publish(bridge.cv2_to_imgmsg(track_img, encoding='bgr8'))
            plot_pub.publish(bridge.cv2_to_imgmsg(plot_img, encoding='bgr8'))
            mask_pub.publish(bridge.cv2_to_imgmsg(marker_mask, encoding='mono8'))
        except Exception as e:
            rospy.logerr(f"Failed to publish images: {e}")

        # Optionally save tracking data as text, as before:
        res = np.hstack((kpt0, deltas))
        np.savetxt(os.path.join(output_dir, "%04d.txt" % img_cnt), res, fmt="%.4f")
        img_cnt += 1

        rate.sleep()

    stream.release()

if __name__ == '__main__':
    rospy.init_node('gelsight_marker_tracking_node')
    main()