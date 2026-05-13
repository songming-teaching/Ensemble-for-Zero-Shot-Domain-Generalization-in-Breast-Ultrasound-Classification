import os
import copy
import time
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score
from scipy.optimize import differential_evolution


# ==========================================
# 1. DATA PROCESSING PIPELINE
# ==========================================
def collect_dataset_paths(dataset_name, dataset_path):
    filepaths, labels = [], []

    if dataset_name == "busi":
        for root, _, files in os.walk(dataset_path):
            for file in files:
                file_lower = file.lower()
                if not file_lower.endswith(('.png', '.jpg', '.jpeg', '.bmp')): continue
                if 'mask' in file_lower or 'normal' in root.lower() or 'normal' in file_lower: continue
                path_str = os.path.join(root, file).lower()
                if 'benign' in path_str:
                    filepaths.append(os.path.join(root, file))
                    labels.append(0)
                elif 'malignant' in path_str:
                    filepaths.append(os.path.join(root, file))
                    labels.append(1)

    elif dataset_name == "busi-uclm":
        csv_path = None
        for root, _, files in os.walk(dataset_path):
            if "INFO.csv" in files:
                csv_path = os.path.join(root, "INFO.csv")
                break
        if csv_path:
            df = pd.read_csv(csv_path, sep=';')
            uclm_map = {}
            for _, row in df.iterrows():
                lbl = str(row['Label']).lower().strip()
                if lbl == 'benign':
                    uclm_map[str(row['Image']).lower()] = 0
                elif lbl == 'malignant':
                    uclm_map[str(row['Image']).lower()] = 1
            for root, _, files in os.walk(dataset_path):
                for file in files:
                    file_lower = file.lower()
                    if not file_lower.endswith(('.png', '.jpg', '.jpeg', '.bmp')): continue
                    if 'mask' in file_lower: continue
                    if file_lower in uclm_map:
                        filepaths.append(os.path.join(root, file))
                        labels.append(uclm_map[file_lower])

    elif dataset_name == "busbra":
        csv_path = None
        for root, _, files in os.walk(dataset_path):
            if "bus_data.csv" in files:
                csv_path = os.path.join(root, "bus_data.csv")
                break
        if csv_path:
            df = pd.read_csv(csv_path)
            busbra_map = {}
            for _, row in df.iterrows():
                lbl = str(row['Pathology']).lower().strip()
                if lbl == 'benign':
                    busbra_map[str(row['ID']).lower()] = 0
                elif lbl == 'malignant':
                    busbra_map[str(row['ID']).lower()] = 1
            for root, _, files in os.walk(dataset_path):
                if 'mask' in root.lower(): continue
                for file in files:
                    file_lower = file.lower()
                    if not file_lower.endswith(('.png', '.jpg', '.jpeg', '.bmp')): continue
                    if 'mask' in file_lower: continue
                    file_id = os.path.splitext(file_lower)[0]
                    if file_id in busbra_map:
                        filepaths.append(os.path.join(root, file))
                        labels.append(busbra_map[file_id])

    return filepaths, labels


class UltrasoundDataset(Dataset):
    def __init__(self, image_paths, class_labels, domain_label, transform=None):
        self.image_paths = image_paths
        self.class_labels = class_labels
        self.domain_label = domain_label
        self.transform = transform

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform: image = self.transform(image)
        return image, torch.tensor(self.class_labels[idx], dtype=torch.long), torch.tensor(self.domain_label,
                                                                                           dtype=torch.long)


train_transform = T.Compose([
    T.Resize((256, 256)), T.RandomAffine(degrees=15, translate=(0.1, 0.1)),
    T.ColorJitter(brightness=0.2), T.ElasticTransform(alpha=50.0, sigma=5.0),
    T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = T.Compose([
    T.Resize((256, 256)), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def setup_experiment(root_data_path, target_dataset_name, batch_size=32):
    datasets = ["busi", "busbra", "busi-uclm"]
    source_paths, source_labels, target_paths, target_labels = [], [], [], []

    for d_name in datasets:
        d_path = os.path.join(root_data_path, d_name)
        paths, labels = collect_dataset_paths(d_name, d_path)
        if d_name == target_dataset_name:
            target_paths.extend(paths)
            target_labels.extend(labels)
        else:
            source_paths.extend(paths)
            source_labels.extend(labels)

    src_train_paths, src_val_paths, src_train_lbls, src_val_lbls = train_test_split(source_paths, source_labels,
                                                                                    test_size=0.2,
                                                                                    stratify=source_labels,
                                                                                    random_state=42)
    tgt_train_paths, tgt_val_paths, tgt_train_lbls, tgt_val_lbls = train_test_split(target_paths, target_labels,
                                                                                    test_size=0.2,
                                                                                    stratify=target_labels,
                                                                                    random_state=42)

    src_train_ds = UltrasoundDataset(src_train_paths, src_train_lbls, 0, train_transform)
    src_val_ds = UltrasoundDataset(src_val_paths, src_val_lbls, 0, val_transform)
    tgt_train_ds = UltrasoundDataset(tgt_train_paths, tgt_train_lbls, 1, train_transform)
    tgt_val_ds = UltrasoundDataset(tgt_val_paths, tgt_val_lbls, 1, val_transform)

    return {
        'source_train': DataLoader(src_train_ds, batch_size=batch_size, shuffle=True, drop_last=True),
        'source_val': DataLoader(src_val_ds, batch_size=batch_size, shuffle=False),
        'target_train': DataLoader(tgt_train_ds, batch_size=batch_size, shuffle=True, drop_last=True),
        'target_val': DataLoader(tgt_val_ds, batch_size=batch_size, shuffle=False)
    }


# ==========================================
# 2. GRADIENT REVERSAL LAYER & ATTENTION BLOCKS
# ==========================================
class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False), nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False), nn.ReLU(),
                                nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=(3 if kernel_size == 7 else 1), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class HaarWaveletTransform2D(nn.Module):
    def __init__(self):
        super(HaarWaveletTransform2D, self).__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.filters = filters.repeat(3, 1, 1, 1)

    def forward(self, x):
        return F.conv2d(x, self.filters.to(x.device), stride=2, groups=3)


# ==========================================
# 3. BRANCH MODELS (1 to 5)
# ==========================================
class SwinDANN(nn.Module):
    def __init__(self, num_classes=2):
        super(SwinDANN, self).__init__()
        self.feature_extractor = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        self.feature_dim = self.feature_extractor.head.in_features
        self.feature_extractor.head = nn.Identity()
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = self.feature_extractor(x)
        class_preds = self.class_classifier(features)
        if alpha is not None:
            return class_preds, self.domain_classifier(GradientReversalLayer.apply(features, alpha))
        return class_preds


class DenseNetSE_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(DenseNetSE_DANN, self).__init__()
        self.features = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT).features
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
        if alpha is not None:
            return class_preds, self.domain_classifier(GradientReversalLayer.apply(features, alpha))
        return class_preds


class ResNetCBAM_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNetCBAM_DANN, self).__init__()
        self.features = nn.Sequential(*list(models.resnet50(weights=models.ResNet50_Weights.DEFAULT).children())[:-2])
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
        if alpha is not None:
            return class_preds, self.domain_classifier(GradientReversalLayer.apply(features, alpha))
        return class_preds


class FDNet_Wavelet_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(FDNet_Wavelet_DANN, self).__init__()
        self.wavelet_transform = HaarWaveletTransform2D()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.conv1 = nn.Conv2d(12, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad(): self.conv1.weight.data = backbone.conv1.weight.data.repeat(1, 4, 1, 1) / 4.0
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
        if alpha is not None:
            return class_preds, self.domain_classifier(GradientReversalLayer.apply(features, alpha))
        return class_preds


class EfficientNetV2_DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(EfficientNetV2_DANN, self).__init__()
        self.features = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT).features
        self.feature_dim = 1280
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.class_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                              nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                               nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x, alpha=None):
        features = torch.flatten(self.pool(self.features(x)), 1)
        class_preds = self.class_classifier(features)
        if alpha is not None:
            return class_preds, self.domain_classifier(GradientReversalLayer.apply(features, alpha))
        return class_preds


# ==========================================
# 4. TRAINING LOOP & ENSEMBLE FUNCTIONS
# ==========================================
def train_weighted_dann(model, dataloaders, num_epochs=25, device=None, save_name='best_model.pth'):
    model = model.to(device)
    weights = torch.tensor([1.0, 2.0]).to(device)
    class_criterion = nn.CrossEntropyLoss(weight=weights)
    domain_criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_model_wts = copy.deepcopy(model.state_dict())
    best_combined_score, best_epoch = 0.0, 0

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        alpha = 2. / (1. + np.exp(-10 * (float(epoch) / num_epochs))) - 1

        # --- TRAIN ---
        model.train()
        len_dataloader = min(len(dataloaders['source_train']), len(dataloaders['target_train']))
        source_iter, target_iter = iter(dataloaders['source_train']), iter(dataloaders['target_train'])
        for _ in range(len_dataloader):
            src_imgs, src_cls, src_dom = next(source_iter)
            tgt_imgs, _, tgt_dom = next(target_iter)
            src_imgs, src_cls, src_dom = src_imgs.to(device), src_cls.to(device), src_dom.to(device)
            tgt_imgs, tgt_dom = tgt_imgs.to(device), tgt_dom.to(device)
            optimizer.zero_grad()
            src_class_preds, src_domain_preds = model(src_imgs, alpha=alpha)
            _, tgt_domain_preds = model(tgt_imgs, alpha=alpha)
            total_loss = class_criterion(src_class_preds, src_cls) + domain_criterion(src_domain_preds,
                                                                                      src_dom) + domain_criterion(
                tgt_domain_preds, tgt_dom)
            total_loss.backward()
            optimizer.step()

        # --- VALIDATE ---
        model.eval()
        all_labels, all_preds, all_probs = [], [], []
        with torch.no_grad():
            for tgt_imgs, tgt_cls, _ in dataloaders['target_val']:
                tgt_imgs = tgt_imgs.to(device)
                val_class_preds = model(tgt_imgs)
                all_labels.extend(tgt_cls.numpy())
                all_preds.extend(torch.max(val_class_preds, 1)[1].cpu().numpy())
                all_probs.extend(F.softmax(val_class_preds, dim=1)[:, 1].cpu().numpy())

        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        print(f"Val | SENSITIVITY: {sens:.4f} | Spec: {spec:.4f} | Alpha: {alpha:.3f}")

        if (sens + spec) > best_combined_score and sens > 0.60:
            best_combined_score = sens + spec
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_name)
            print(f"      --> [New Best Model Saved! Score: {best_combined_score:.4f}]")

    model.load_state_dict(best_model_wts)
    return model


def objective_function(weights, model_probs, true_labels):
    ensemble_preds = (np.tensordot(weights / np.sum(weights), model_probs, axes=(0, 0)) >= 0.5).astype(int)
    cm = confusion_matrix(true_labels, ensemble_preds, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        if sens < 0.75: return 10.0
        return -(sens + spec)
    return 10.0


# ==========================================
# 5. EXECUTE ROUND 3 (BUS-UCLM)
# ==========================================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 STARTING ROUND 3: TARGET DOMAIN = BUS-UCLM 🚀")
    print("=" * 60)

    root_path = "/home/song_5315/ml-project/paper1st/data"
    dataloaders_round3 = setup_experiment(root_path, target_dataset_name="busi-uclm", batch_size=16)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Train Models
    models_to_train = [
        ("Swin DANN", SwinDANN, 'best_swin_dann_round3.pth'),
        ("DenseNet121 + SE", DenseNetSE_DANN, 'best_densenet_se_dann_round3.pth'),
        ("ResNet50 + CBAM", ResNetCBAM_DANN, 'best_resnet_cbam_dann_round3.pth'),
        ("FDNet (Wavelet)", FDNet_Wavelet_DANN, 'best_fdnet_wavelet_dann_round3.pth'),
        ("EfficientNet-V2", EfficientNetV2_DANN, 'best_efficientnet_dann_round3.pth')
    ]

    trained_models = []
    for name, ModelClass, save_path in models_to_train:
        print(f"\n--- Model: {name} ---")
        model = ModelClass(num_classes=2).to(device)
        if os.path.exists(save_path):
            print(f"✅ Found '{save_path}'. Skipping training!")
            model.load_state_dict(torch.load(save_path, weights_only=True))
        else:
            model = train_weighted_dann(model, dataloaders_round3, num_epochs=25, device=device, save_name=save_path)
        model.eval()
        trained_models.append(model)

    # Ensemble
    print("\n" + "=" * 50)
    print("🧠 INITIATING ROUND 3 ENSEMBLE OPTIMIZATION 🧠")

    all_labels, all_model_probs = [], [[] for _ in range(5)]
    with torch.no_grad():
        for tgt_imgs, tgt_cls, _ in dataloaders_round3['target_val']:
            all_labels.extend(tgt_cls.numpy())
            for i, model in enumerate(trained_models):
                all_model_probs[i].extend(F.softmax(model(tgt_imgs.to(device)), dim=1)[:, 1].cpu().numpy())

    true_labels_r3 = np.array(all_labels)
    model_probs_r3 = np.array(all_model_probs)

    print("Running Genetic Algorithm (Minimum 8% per model)...")
    bounds = [(0.08, 1.0) for _ in range(5)]
    result = differential_evolution(objective_function, bounds, args=(model_probs_r3, true_labels_r3),
                                    strategy='best1bin', maxiter=100, popsize=15, mutation=(0.5, 1.0),
                                    recombination=0.7, seed=42)
    optimal_weights_r3 = result.x / np.sum(result.x)

    ensemble_probs_r3 = np.tensordot(optimal_weights_r3, model_probs_r3, axes=(0, 0))
    ensemble_preds_r3 = (ensemble_probs_r3 >= 0.5).astype(int)

    cm = confusion_matrix(true_labels_r3, ensemble_preds_r3, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\n" + "=" * 50)
    print("🚀 ROUND 3 FINAL ENSEMBLE METRICS (TARGET: BUS-UCLM) 🚀")
    print("=" * 50)
    print(f"Model Weights: {np.round(optimal_weights_r3, 4)}")
    print(f"Accuracy:    {(tp + tn) / len(true_labels_r3):.4f}")
    print(f"Sensitivity: {tp / (tp + fn) if (tp + fn) > 0 else 0:.4f}")
    print(f"Specificity: {tn / (tn + fp) if (tn + fp) > 0 else 0:.4f}")
    print(f"F1-Score:    {f1_score(true_labels_r3, ensemble_preds_r3, zero_division=0):.4f}")
    print(f"AUC:         {roc_auc_score(true_labels_r3, ensemble_probs_r3):.4f}")
    print("=" * 50)