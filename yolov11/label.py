import os
import numpy as np
import cv2

MOTIONS = ['normal_inc', 'shear_inc', 'shear_dec', 'normal_dec']

RAW_IMAGE_ROOT = "unet/dataset/image"
MARKER_ROOT = "unet/dataset/marker"
OUT_LABELS = "yolov11/label/all"

os.makedirs(OUT_LABELS, exist_ok=True)

def extract_full_contour_polygons(mask, min_area=2):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area: continue
        pts = cnt.squeeze(1)
        if pts.ndim != 2 or len(pts) < 3: continue
        polygons.append(pts)
    return polygons

def get_all_pairs(raw_root, marker_root):
    for shape in sorted(os.listdir(raw_root)):
        shape_path = os.path.join(raw_root, shape)
        if not os.path.isdir(shape_path): continue
        marker_path = os.path.join(marker_root, shape)
        if not os.path.isdir(marker_path): continue
        for idx in sorted([x for x in os.listdir(shape_path) if x.isdigit()], key=int):
            idx_fp = os.path.join(shape_path, idx)
            marker_idx = os.path.join(marker_path, idx)
            if not os.path.isdir(idx_fp) or not os.path.isdir(marker_idx): continue
            images, motions, frames = [], [], []
            for motion in MOTIONS:
                motion_fp = os.path.join(idx_fp, motion)
                if not os.path.isdir(motion_fp): continue
                for fname in sorted([x for x in os.listdir(motion_fp) if x.endswith('.jpg')],
                                    key=lambda n: int(os.path.splitext(n)[0])):
                    images.append(os.path.join(motion_fp, fname))
                    motions.append(motion)
                    frames.append(fname)
            marker_files = sorted([x for x in os.listdir(marker_idx) if x.endswith('.npy')],
                                  key=lambda n: int(os.path.splitext(n)[0]))
            markers = [os.path.join(marker_idx, x) for x in marker_files]
            n = min(len(images), len(markers))
            for i in range(n):
                yield images[i], markers[i], shape, idx, motions[i], frames[i]

def process_and_write_labels():
    for img_fp, mkr_fp, shape, idx, motion, fname in get_all_pairs(RAW_IMAGE_ROOT, MARKER_ROOT):
        base = f"{shape}_{idx}_{motion}_{os.path.splitext(fname)[0]}"
        out_label = os.path.join(OUT_LABELS, base + '.txt')
        # Marker mask
        packed = np.load(mkr_fp)
        unpacked = np.unpackbits(packed)[:640*480]
        mask = unpacked.reshape(640,480).astype(np.uint8)
        img = cv2.imread(img_fp)
        ih, iw = img.shape[:2]
        if (iw, ih) != (640,480):
            mask = cv2.resize(mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask > 0).astype(np.uint8) * 255
        polygons = extract_full_contour_polygons(mask_bin)
        with open(out_label, 'w') as f:
            for poly in polygons:
                norm_poly = poly / np.array([iw, ih])
                pts_flat = " ".join([f"{p:.6f}" for point in norm_poly for p in point])
                f.write(f"0 {pts_flat}\n")
        print(f"Wrote {out_label} with {len(polygons)} markers.")

if __name__=="__main__":
    process_and_write_labels()
