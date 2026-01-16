# src/anomaly.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import cv2
import numpy as np
import os
from tqdm import tqdm


# -------------------------------------------------
# Dataset: Extract grayscale frames from videos
# -------------------------------------------------
class VideoFrameDataset(Dataset):
    def __init__(self, video_paths, size=(128, 128), max_frames=None):
        self.frames = []
        self.size = size

        for vp in video_paths:
            cap = cv2.VideoCapture(vp)
            cnt = 0

            while True:
                ret, f = cap.read()
                if not ret:
                    break

                f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                f = cv2.resize(f, self.size)
                f = f.astype("float32") / 255.0
                self.frames.append(f)

                cnt += 1
                if max_frames and cnt >= max_frames:
                    break

            cap.release()

        self.frames = np.array(self.frames)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        x = self.frames[idx]
        return x[np.newaxis, ...]   # (1, H, W)


# -------------------------------------------------
# Tiny Convolutional Autoencoder
# -------------------------------------------------
class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU()
        )

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.enc(x)
        out = self.dec(z)
        return out


# -------------------------------------------------
# Training function
# -------------------------------------------------
def train_autoencoder(
    video_paths,
    out_path,
    epochs=10,
    batch_size=32,
    lr=1e-3,
    device="cpu"
):
    ds = VideoFrameDataset(video_paths, size=(128, 128), max_frames=2000)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = ConvAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        running = 0.0
        for xb in tqdm(dl, desc=f"Epoch {ep}"):
            xb = xb.to(device)

            out = model(xb)
            loss = loss_fn(out, xb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item()

        print(f"Epoch {ep} loss {running / len(dl):.6f}")

    torch.save(model.state_dict(), out_path)
    return out_path


# -------------------------------------------------
# Load trained model
# -------------------------------------------------
def load_autoencoder(weights_path, device="cpu"):
    model = ConvAE().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


# -------------------------------------------------
# Anomaly score for a single frame
# -------------------------------------------------
def anomaly_score_frame(model, frame_gray, device="cpu"):
    """
    frame_gray: H x W grayscale image (0–255)
    """
    f = cv2.resize(frame_gray, (128, 128)).astype("float32") / 255.0
    x = torch.from_numpy(f)[None, None, ...].to(device)

    with torch.no_grad():
        out = model(x)
        err = ((out - x) ** 2).mean().item()

    return float(err)
