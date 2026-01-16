import torch
import torchvision.models as models
import torchvision.transforms as T
import numpy as np

class ReID:
    def __init__(self, device="cpu"):
        self.device = device
        model = models.resnet18(pretrained=True)
        self.encoder = torch.nn.Sequential(*list(model.children())[:-1])
        self.encoder.eval().to(device)

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((128, 64)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

        self.gallery = {}

    def extract(self, img):
        img = img[..., ::-1].copy()
        x = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.encoder(x).squeeze().cpu().numpy()
        return feat / (np.linalg.norm(feat) + 1e-6)

    def add(self, pid, feat):
        self.gallery[pid] = feat


def cosine_similarity(f1, f2):
    return np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-6)
