import os
import shutil

RAW_IMAGE_ROOT = "raw_image"
OUT_IMG_ALL = "yolov11_dataset/images/all"
os.makedirs(OUT_IMG_ALL, exist_ok=True)

motions = ['normal_inc', 'shear_inc', 'shear_dec', 'normal_dec']

for obj in os.listdir(RAW_IMAGE_ROOT):
    obj_dir = os.path.join(RAW_IMAGE_ROOT, obj)
    if not os.path.isdir(obj_dir): continue
    for idx in os.listdir(obj_dir):
        idx_dir = os.path.join(obj_dir, idx)
        if not os.path.isdir(idx_dir): continue
        for motion in motions:
            motion_dir = os.path.join(idx_dir, motion)
            if not os.path.isdir(motion_dir): continue
            for imgfile in os.listdir(motion_dir):
                if not imgfile.lower().endswith('.jpg'): continue
                src = os.path.join(motion_dir, imgfile)
                base = f"{obj}_{idx}_{motion}_{os.path.splitext(imgfile)[0]}.jpg"
                dst = os.path.join(OUT_IMG_ALL, base)
                shutil.copy2(src, dst)
print("All images flattened into", OUT_IMG_ALL)
