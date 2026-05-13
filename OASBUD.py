import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision import models
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score


# ==========================================
# 1. PAD-TO-SQUARE & DATA LOADING
# ==========================================
class PadToSquare(object):
    def __call__(self, img):
        w, h = img.size
        max_wh = np.max([w, h])
        hp, vp = int((max_wh - w) / 2), int((max_wh - h) / 2)
        return TF.pad(img, (hp, vp, max_wh - w - hp, max_wh - h - vp), 0, 'constant')


eval_transform = T.Compose([
    PadToSquare(),
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def collect_oasbud_swapped(extracted_path):
    filepaths, labels = [], []
    for label_str in ['0', '1']:
        folder_path = os.path.join(extracted_path, label_str)
        if not os.path.exists(folder_path): continue

        # LABEL SWAP LOGIC: '0' becomes 1, '1' becomes 0
        actual_label = 1 if label_str == '0' else 0

        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    filepaths.append(os.path.join(root, file))
                    labels.append(actual_label)
    return filepaths, labels


class OASBUDDataset(Dataset):
    def __init__(self, image_paths, class_labels, transform=None):
        self.image_paths, self.class_labels, self.transform = image_paths, class_labels, transform

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform: image = self.transform(image)
        return image, torch.tensor(self.class_labels[idx], dtype=torch.long)


# ==========================================
# 2. FULL ORIGINAL MODEL DEFINITIONS (Ensures proper weight loading)
# ==========================================
class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha): ctx.alpha = alpha; return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output): return grad_output.neg() * ctx.alpha, None


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, channels // reduction, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool, self.max_pool = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False), nn.ReLU(),
                                nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x): return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=(3 if kernel_size == 7 else 1), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x): return self.sigmoid(
        self.conv1(torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca, self.sa = ChannelAttention(in_planes, ratio), SpatialAttention(kernel_size)

    def forward(self, x): return x * self.ca(x) * self.sa(x)


class HaarWaveletTransform2D(nn.Module):
    def __init__(self):
        super(HaarWaveletTransform2D, self).__init__()
        ll, lh, hl, hh = torch.tensor([[0.5, 0.5], [0.5, 0.5]]), torch.tensor([[-0.5, -0.5], [0.5, 0.5]]), torch.tensor(
            [[-0.5, 0.5], [-0.5, 0.5]]), torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        self.filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1).repeat(3, 1, 1, 1)

    def forward(self, x): return F.conv2d(x, self.filters.to(x.device), stride=2, groups=3)


class SwinDANN(nn.Module):
    def __init__(self, num_classes=2):
        super(SwinDANN, self).__init__()
        self.feature_extractor = models.swin_t(weights=None)
        self.feature_dim = self.feature_extractor.head.in_features
        self.feature_extractor.head = nn.Identity()
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = self.feature_extractor(x)
        class_preds = self.class_classifier(features)
        return class_preds


class DenseNetSE_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(DenseNetSE_DANN, self).__init__()
        self.features = models.densenet121(weights=None).features
        self.feature_dim = 1024
        self.se_block = SEBlock(channels=self.feature_dim, reduction=16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = torch.flatten(self.pool(self.se_block(self.features(x))), 1)
        class_preds = self.class_classifier(features)
        return class_preds


class ResNetCBAM_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNetCBAM_DANN, self).__init__()
        self.features = nn.Sequential(*list(models.resnet50(weights=None).children())[:-2])
        self.feature_dim = 2048
        self.cbam = CBAM(in_planes=self.feature_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = torch.flatten(self.pool(self.cbam(self.features(x))), 1)
        class_preds = self.class_classifier(features)
        return class_preds


class FDNet_Wavelet_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(FDNet_Wavelet_DANN, self).__init__()
        self.wavelet_transform = HaarWaveletTransform2D()
        backbone = models.resnet18(weights=None)
        self.conv1 = nn.Conv2d(12, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1, self.relu, self.maxpool = backbone.bn1, backbone.relu, backbone.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 512
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        x = self.layer4(self.layer3(
            self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(self.wavelet_transform(x)))))))))
        features = torch.flatten(self.pool(x), 1)
        class_preds = self.class_classifier(features)
        return class_preds


class EfficientNetV2_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(EfficientNetV2_DANN, self).__init__()
        self.features = models.efficientnet_v2_s(weights=None).features
        self.feature_dim = 1280
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = torch.flatten(self.pool(self.features(x)), 1)
        class_preds = self.class_classifier(features)
        return class_preds


# ==========================================
# 3. EXECUTION
# ==========================================
def evaluate_oasbud(data_path, weights):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Running True Zero-Shot Verification on: {device}")

    paths, labels = collect_oasbud_swapped(data_path)
    eval_loader = DataLoader(OASBUDDataset(paths, labels, transform=eval_transform), batch_size=32, shuffle=False)

    models_list = [
        SwinDANN().to(device), DenseNetSE_DANN().to(device), ResNetCBAM_DANN().to(device),
        FDNet_Wavelet_DANN().to(device), EfficientNetV2_DANN().to(device)
    ]
    weight_files = [
        'best_swin_dann_round3.pth', 'best_densenet_se_dann_round3.pth',
        'best_resnet_cbam_dann_round3.pth', 'best_fdnet_wavelet_dann_round3.pth',
        'best_efficientnet_dann_round3.pth'
    ]

    # strict=True ensures PyTorch loudly tells us if something doesn't load perfectly!
    for m, f in zip(models_list, weight_files):
        m.load_state_dict(torch.load(f, map_location=device, weights_only=True), strict=True)
        m.eval()

    all_labels, all_model_probs = [], [[] for _ in range(5)]
    with torch.no_grad():
        for imgs, cls_lbls in eval_loader:
            all_labels.extend(cls_lbls.numpy())
            imgs = imgs.to(device)
            for i, model in enumerate(models_list):
                all_model_probs[i].extend(F.softmax(model(imgs), dim=1)[:, 1].cpu().numpy())

    true_labels = np.array(all_labels)
    ensemble_probs = np.tensordot(weights, np.array(all_model_probs), axes=(0, 0))
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    # Calculate Metrics
    cm = confusion_matrix(true_labels, ensemble_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = (tp + tn) / len(true_labels)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = f1_score(true_labels, ensemble_preds, zero_division=0)
    try:
        auc = roc_auc_score(true_labels, ensemble_probs)
    except:
        auc = 0.0

    print("\n" + "=" * 50)
    print("🌟 OASBUD TRUE ZERO-SHOT VALIDATION (Correct Labels) 🌟")
    print("=" * 50)
    print(f"Tested on:   {len(true_labels)} Images")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Sensitivity: {sens:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"AUC:         {auc:.4f}")
    print("=" * 50)
    print("📊 CONFUSION MATRIX:")
    print(f"                     Predicted Benign (0)   Predicted Malignant (1)")
    print(f"Actual Benign (0)  | TN: {tn:<18} | FP: {fp:<20} |")
    print(f"Actual Malig. (1)  | FN: {fn:<18} | TP: {tp:<20} |")
    print("=" * 50)


if __name__ == "__main__":
    oasbud_folder = "/home/song_5315/ml-project/paper1st/data/oasbud_extracted"
    round3_weights = np.array([0.2395, 0.3997, 0.1705, 0.0620, 0.1283])
    evaluate_oasbud(oasbud_folder, round3_weights)