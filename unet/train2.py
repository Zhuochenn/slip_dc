import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

MOTIONS = ['normal_inc', 'shear_inc', 'shear_dec', 'normal_dec']

# ---- Dataset ----
class MarkerImageConcatDataset(Dataset):
    """
    For a single (shape, idx):
      - Loads all images from raw_image/{shape}/{idx}/{motion}/*.jpg in motion order.
      - Loads all markers from marker/{shape}/{idx}/*.npy in order.
      - Pairs images+markers by index.
    """
    def __init__(self, marker_dir, image_dir, motions=MOTIONS, img_size=(256,256), debug=False):
        self.img_mask_pairs = []
        self.used = 0
        # 1. Collect raw images (relative and absolute paths)
        image_paths = []
        image_relpaths = []
        for mot in motions:
            motion_dir = os.path.join(image_dir, mot)
            if not os.path.isdir(motion_dir): continue
            files = sorted(
                [f for f in os.listdir(motion_dir) if f.endswith('.jpg')],
                key=lambda x: int(os.path.splitext(x)[0])
            )
            for fname in files:
                image_paths.append(os.path.join(motion_dir, fname))
                image_relpaths.append(os.path.join(
                    os.path.basename(os.path.dirname(image_dir)),
                    os.path.basename(image_dir), mot, fname
                ))

        # 2. Collect marker files (ignore .csv/.jpg/etc)
        marker_files = sorted(
            [f for f in os.listdir(marker_dir) if f.endswith('.npy')],
            key=lambda x: int(os.path.splitext(x)[0])
        )
        marker_paths = [os.path.join(marker_dir, f) for f in marker_files]
        marker_relpaths = [os.path.join(
            os.path.basename(os.path.dirname(marker_dir)),
            os.path.basename(marker_dir), f
        ) for f in marker_files]

        # 3. Pair and trim by the minimum length
        if len(marker_paths) != len(image_paths):
            print(f"WARNING: Image/marker count mismatch for {image_dir}! Images: {len(image_paths)} Markers: {len(marker_paths)}")
        self.used = min(len(marker_paths), len(image_paths))
        self.img_mask_pairs = list(zip(
            image_paths[:self.used],
            marker_paths[:self.used],
            image_relpaths[:self.used],
            marker_relpaths[:self.used]
        ))
        # if debug:
        #     # print(f"\n[ MAPPING: {os.path.relpath(image_dir)} ]")
        #     for i, (a,b,c,d) in enumerate(self.img_mask_pairs):
        #         # print(f"{i:04d}: IMG '{c}' <---> MARKER '{d}'")

        self.img_transform = transforms.Compose([
            transforms.Resize(img_size, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(img_size, interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])
    def __len__(self):
        return self.used
    def __getitem__(self, idx):
        img_fp, marker_fp, _, _ = self.img_mask_pairs[idx]
        img = Image.open(img_fp).convert('RGB')
        img = self.img_transform(img)
        packed = np.load(marker_fp)
        unpacked = np.unpackbits(packed)[:640*480]
        mask = unpacked.reshape(640,480).astype(np.uint8)*255
        mask = self.mask_transform(mask)
        return img, mask

# ---- Small UNet ----
class UNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3):
        super().__init__()
        def CBR(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        self.enc1 = CBR(input_channels, 32)
        self.enc2 = CBR(32, 64)
        self.enc3 = CBR(64, 128)
        self.pool = nn.MaxPool2d(2,2)
        self.dec2 = CBR(128+64, 64)
        self.dec1 = CBR(64+32, 32)
        self.final = nn.Conv2d(32, num_classes, 1)
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = F.interpolate(e3, scale_factor=2, mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], 1))
        d1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], 1))
        out = self.final(d1)
        return out

# ----- Training -----
def main(
    marker_root = "marker",
    image_root  = "raw_image",
    motions = MOTIONS,
    img_size = (256,256),
    batch_size = 8,
    num_epochs = 40,
    lr = 1e-3,
    debug_print = True,
    use_all_data = True,       # Set False to only use specified shape/idx
    shape_select = None,       # e.g., "cone"
    idx_select = None          # e.g., "1"
):
    datasets = []
    for shape in sorted(os.listdir(image_root)):
        shape_path = os.path.join(image_root, shape)
        if not os.path.isdir(shape_path): continue
        marker_shape = os.path.join(marker_root, shape.split("-")[0] if "-" in shape else shape)
        if not os.path.isdir(marker_shape): continue
        for idx in sorted([f for f in os.listdir(shape_path) if f.isdigit()], key=lambda x:int(x)):
            idx_path = os.path.join(shape_path, idx)
            if not os.path.isdir(idx_path): continue
            marker_idx = os.path.join(marker_shape, idx)
            if not os.path.isdir(marker_idx): continue
            if not use_all_data:
                if (shape_select is not None and shape != shape_select): continue
                if (idx_select is not None and idx != idx_select): continue
            ds = MarkerImageConcatDataset(marker_idx, idx_path, motions, img_size, debug=debug_print)
            if len(ds) > 0:
                datasets.append(ds)

    if len(datasets) == 0:
        raise RuntimeError("No valid datasets found!")
    full_ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    dataloader = DataLoader(full_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device).float()
            optimizer.zero_grad()
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, masks.squeeze(1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=loss.item())
        epoch_loss = running_loss / len(full_ds)
        print(f"Epoch {epoch+1} Loss: {epoch_loss:.4f}")
        torch.save(model.state_dict(), f'unet_shapeimg_epoch{epoch+1}.pth')

if __name__ == "__main__":
    main(
        marker_root = "unet/dataset/marker",         # <- adjust if needed
        image_root  = "unet/dataset/image",      # <- adjust if needed
        motions = MOTIONS,
        img_size = (256,256),
        batch_size = 32,
        num_epochs = 40,
        lr = 1e-3,
        debug_print = True,   # Set to True to see mapping printout for each shape/idx!
        use_all_data = True,  # Set to False to train on only one shape/idx
        shape_select = None,  # e.g., "cone"
        idx_select = None     # e.g., "1"
    )

