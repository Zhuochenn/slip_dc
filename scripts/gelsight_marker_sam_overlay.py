#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt
from PIL import Image as PILImage
from torchvision import transforms
import os
import sys

# === Marker detection functions ===
from skimage import measure

def find_marker(
        frame,
        morphop_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)),
        morphclose_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)),
        dilate_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)),
        mask_range=(150, 255), min_value=70,
        morphop_iter=1, morphclose_iter=1, dilate_iter=1, white_color=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    img_lblur = cv2.GaussianBlur(gray, (15,15),5)
    im_blur_sub = img_lblur - gray + 128
    blur_mask = np.logical_and(im_blur_sub >= mask_range[0], im_blur_sub <= mask_range[1])
    value = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[...,-1]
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

def dialated_img(img,
                 kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4,4)),
                 dilation_iter=5,
                 erosion_iter=3):
    img = cv2.dilate(img,kernel,iterations=dilation_iter)
    img = cv2.erode(img,kernel,iterations=erosion_iter)
    return img

def find_center(img):
    img_dialted = dialated_img(img)
    img_ref_bin = img_dialted > 254
    img_ref_labelled = measure.label(img_ref_bin)
    img_ref_props = measure.regionprops(img_ref_labelled)
    p0 = [[pro.centroid[1], pro.centroid[0]] for pro in img_ref_props]
    p0 = np.array(p0, dtype=np.int32)
    return p0

# --- Main Marker Sam Segmentation ---
def marker_extractor_box_from_frame(frame_rgb, model, box_length=15, white_color=False):
    marker_cv = find_marker(frame_rgb, white_color=white_color)
    input_points = find_center(marker_cv)
    points = len(input_points)
    mask = np.zeros(frame_rgb.shape[:2], dtype=np.uint8)
    if len(input_points) == 0:
        return mask

    # PIL Image is not needed, work directly with cv2 frame
    tensor_img = transforms.ToTensor()(frame_rgb).unsqueeze(0).cuda()
    input_box = [[p[0] - box_length, p[1] - box_length, p[0] + box_length, p[1] + box_length] for p in input_points]
    num_queries = len(input_points)
    if num_queries == 0:
        return mask

    input_box = torch.tensor([input_box], dtype=torch.int32).cuda()  # [1, N, 4]
    input_labels_in = torch.tensor([2, 3], dtype=torch.int32)[None, None].repeat(1, num_queries, 1).cuda()  # [1, N, 2]
    input_points_in = input_box.view(1, num_queries, 2, 2).cuda()  # [1, N, 2, 2]

    with torch.no_grad():
        predicted_logits, predicted_iou = model(tensor_img, input_points_in, input_labels_in)
    mask_segs = torch.ge(predicted_logits, 0).cpu().numpy()[0, :, 0, :, :]  # [N, H, W]
    for seg in mask_segs:
        mask = np.logical_or(mask, seg)
    mask = mask.astype(np.uint8) * 255
    return mask

def main():
    rospy.init_node('gelsight_marker_tracking_fast_node')

    cam_id = rospy.get_param('~cam_id', 4)
    output_dir = rospy.get_param('~output_dir', 'marker_shift')
    box_length = rospy.get_param('~box_length', 15)
    white_color = rospy.get_param('~white_color', False)

    # Load EfficientSAM-Tiny via PyTorch (fast!)
    print("Loading EfficientSAM-Tiny (PyTorch)...")
    model = build_efficient_sam_vitt().cuda().eval()
    print("EfficientSAM-Tiny loaded!")

    bridge = CvBridge()
    raw_pub = rospy.Publisher('/gelsight_op', Image, queue_size=1)
    mask_pub = rospy.Publisher('/gelsight_op_mask', Image, queue_size=1)

    print(f"Opening camera {cam_id} ...")
    stream = cv2.VideoCapture(cam_id)
    if not stream.isOpened():
        rospy.logerr(f"Camera {cam_id} could not be opened.")
        sys.exit(1)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_cnt = 0
    rate = rospy.Rate(30)
    rospy.loginfo("Gelsight marker tracking (EfficientSAM box/fast) started.")

    while not rospy.is_shutdown():
        ret, frame_bgr = stream.read()
        if not ret:
            rospy.logwarn('Failed to get frame from camera.')
            rate.sleep()
            continue

        # --- Convert to RGB for model ---
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # --- Segment markers using box EfficientSAM (single batch model call) ---
        marker_mask = marker_extractor_box_from_frame(frame_rgb, model, box_length=box_length, white_color=white_color)
        mask_overlay = frame_bgr.copy()
        mask = marker_mask.astype(bool)
        if mask.shape != mask_overlay.shape[:2]:
            rospy.logerr(f"Mask shape {mask.shape} mismatch, overlay image shape {mask_overlay.shape[:2]}")
            continue
        mask_overlay[mask] = (0, 255, 0)

        # --- Publish ROS Images ---
        try:
            raw_msg = bridge.cv2_to_imgmsg(frame_bgr, encoding='bgr8')
            raw_pub.publish(raw_msg)
            mask_msg = bridge.cv2_to_imgmsg(mask_overlay, encoding='bgr8')
            mask_pub.publish(mask_msg)
        except Exception as e:
            rospy.logerr(f"Failed to publish image: {e}")

        # Optional: Save each result if you want (filesystem debug/testing)
        # cv2.imwrite(os.path.join(output_dir, f"{img_cnt:04d}_mask.jpg"), mask_overlay)

        # Display for local debug
        cv2.imshow('Raw camera image', frame_bgr)
        cv2.imshow('Marker mask overlay', mask_overlay)
        key = cv2.waitKey(1)
        if key == 27:  # ESC pressed
            rospy.loginfo("ESC pressed, exiting!")
            break
        img_cnt += 1
        rate.sleep()

    stream.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

