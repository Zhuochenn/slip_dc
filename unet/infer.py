import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# ---- Minimal UNet (must match train script) ----
import torch.nn as nn
import torch.nn.functional as F
class UNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3):
        super().__init__()
        def CBR(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        self.enc1 = CBR(input_channels,32)
        self.enc2 = CBR(32,64)
        self.enc3 = CBR(64,128)
        self.pool = nn.MaxPool2d(2,2)
        self.dec2 = CBR(128+64,64)
        self.dec1 = CBR(64+32,32)
        self.final = nn.Conv2d(32, num_classes, 1)
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = F.interpolate(e3,scale_factor=2,mode='bilinear',align_corners=False)
        d2 = self.dec2(torch.cat([d2,e2],1))
        d1 = F.interpolate(d2,scale_factor=2,mode='bilinear',align_corners=False)
        d1 = self.dec1(torch.cat([d1,e1],1))
        return self.final(d1)

# ---- Inference Utilities ----
def load_image(img_path, img_size=(256,256)):
    pil = Image.open(img_path).convert('RGB')
    tf = transforms.Compose([
        transforms.Resize(img_size, interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor()
    ])
    return tf(pil).unsqueeze(0)  # (1,3,H,W)

def save_mask(mask_tensor, out_path):
    # mask_tensor: torch.Tensor, shape (1, H, W) or (H,W)
    data = (mask_tensor.cpu().numpy().squeeze() * 255).astype(np.uint8)
    Image.fromarray(data).save(out_path)

def infer_img(model, img_path, device, out_path, img_size=(256,256), threshold=0.5):
    img = load_image(img_path, img_size=img_size).to(device)
    with torch.no_grad():
        logit = model(img)
        mask = (torch.sigmoid(logit) > threshold).float()
        save_mask(mask, out_path)

def infer_folder(
    model, 
    input_folder, 
    output_folder, 
    img_size=(256,256), 
    threshold=0.5,
):
    os.makedirs(output_folder, exist_ok=True)
    for fname in sorted(os.listdir(input_folder)):
        if not fname.endswith('.jpg'):
            continue
        in_fp = os.path.join(input_folder, fname)
        out_fp = os.path.join(output_folder, fname.replace('.jpg','_mask.png'))
        infer_img(model, in_fp, device, out_fp, img_size, threshold)
        print(f"Predicted {in_fp} -> {out_fp}")

if __name__ == "__main__":
    # ---- SETTINGS ----
    checkpoint = "unet_shapeimg_epoch6.pth"   # Path to model weights
    img_size = (256,256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Choose one scenario:
    # 1.  Single image:
    # img_path = "unet/dataset/image/cylinder_si/5/normal_inc/0002.jpg"
    # out_path = "ounet/output/1.png"
    # os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # 2.  All images in one motion folder:
    shape = "sphere"
    idx   = "120"
    motion = "shear_inc"
    input_folder = f"unet/dataset/image/{shape}/{idx}/{motion}"
    output_folder = f"unet/output/{shape}_{idx}_{motion}"
    os.makedirs(output_folder,exist_ok=True)
    
    # ---- LOAD MODEL ----
    model = UNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    print("Model loaded!")

    # ---- RUN INFERENCE ----
    # Option 1: Single image
    # infer_img(model, img_path, device, out_path, img_size)
    
    # Option 2: Whole folder
    infer_folder(model, input_folder, output_folder, img_size)
    print(f"Done! Masks saved in {output_folder}/")

    # To do a whole index: just call infer_folder() for each motion folder.

