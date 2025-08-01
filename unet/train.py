
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torch.optim as optim
from tqdm import tqdm

# --------- Dataset ---------
class MarkerRawImageDatasetMulti(Dataset):
    def __init__(self, marker_root, image_root, motions=None, img_size=(256,256)):
        '''
        marker_root: top path to marker, eg. markerdataset/marker/
        image_root : top path to images, eg. dataset/image/
        motions    : list of motions, order as in preprocessing
        '''
        if motions is None:
            motions = ["normal_inc", "shear_inc", "shear_dec", "normal_dec"]
        self.motions = motions
        self.img_size = img_size

        self.pairs = []  # (raw_image_path, marker_path)

        # for each shape
        for shape in os.listdir(image_root):
            shape_path = os.path.join(image_root, shape)
            if not os.path.isdir(shape_path): continue
            # The matching marker shape directory
            shape_name = shape.split("-")[0] if "-" in shape else shape
            marker_shape = os.path.join(marker_root, shape_name)
            if not os.path.isdir(marker_shape): continue

            # For each index under shape (e.g., 1, 2, 3, ...)
            for idx in os.listdir(shape_path):
                idx_path = os.path.join(shape_path, idx)
                if not os.path.isdir(idx_path): continue
                marker_idx = os.path.join(marker_shape, idx)
                if not os.path.isdir(marker_idx): continue

                # For each motion
                for mot in self.motions:
                    image_motion_dir = os.path.join(idx_path, mot)
                    # Order by numerically-sorted filename
                    if not os.path.isdir(image_motion_dir): continue
                    img_fns = sorted([f for f in os.listdir(image_motion_dir) if f.endswith(".jpg")],
                                     key=lambda x:int(x.split(".")[0]))
                    for img_fn in img_fns:
                        # the marker .npy file, index matches the position
                        marker_fn = os.path.join(marker_idx, img_fn.replace(".jpg", ".npy"))
                        img_fp = os.path.join(image_motion_dir, img_fn)
                        if os.path.isfile(marker_fn) and os.path.isfile(img_fp):
                            self.pairs.append((img_fp, marker_fn))

        print(f"Dataset found {len(self.pairs)} pairs.")

        # transforms
        self.transform = transforms.Compose([
            transforms.Resize(self.img_size, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.img_size, interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),  # will be 0/1 floats
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_fp, marker_fp = self.pairs[idx]

        # --- Image ---
        image = Image.open(img_fp).convert('RGB')
        image = self.transform(image)

        # --- Marker ---
        packed = np.load(marker_fp)
        unpacked = np.unpackbits(packed)[:640*480]
        mask = unpacked.reshape(640,480).astype(np.uint8)*255
        mask_img = self.mask_transform(mask)

        return image, mask_img

# --- Simple UNet ---
class UNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3):
        super().__init__()
        def CBR(in_ch, out_ch):  # Conv-BatchNorm-ReLU
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        self.enc1 = CBR(input_channels, 32)
        self.enc2 = CBR(32, 64)
        self.enc3 = CBR(64, 128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dec2 = CBR(128 + 64, 64)
        self.dec1 = CBR(64 + 32, 32)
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

# --- Training Script ---
def train():
    
    BATCH_SIZE = 8
    NUM_EPOCHS = 40
    LR = 0.001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    marker_root = 'unet/dataset/marker'
    image_root = 'unet/dataset/image'
    motions = ["normal_inc", "shear_inc", "shear_dec", "normal_dec"]
    img_size = (256,256)

    dataset = MarkerRawImageDatasetMulti(
        marker_root=marker_root,
        image_root=image_root,
        motions=motions,
        img_size=img_size,
    )
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = UNet(num_classes=1, input_channels=3).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        tqdm_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        for images, masks in tqdm_bar:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE).float()
            optimizer.zero_grad()
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, masks.squeeze(1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            tqdm_bar.set_postfix(loss=loss.item())
        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")
        torch.save(model.state_dict(), f'unet_multilevel_marker_epoch{epoch+1}.pth')

if __name__ == "__main__":
    train()

