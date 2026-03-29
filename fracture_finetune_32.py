import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets
from tqdm import tqdm
import numpy as np
import os
from sklearn.metrics import f1_score, cohen_kappa_score, classification_report, recall_score
from sklearn.model_selection import train_test_split

# --- 1. MODEL ---

class FractureNet(nn.Module):
    def __init__(self, pretrain_path="fused_encoder_weights.pth"):
        super().__init__()

        # ✅ Changed from preprocess_dataset to your actual file
        from convmae_pretrain import ConvMAE
        base = ConvMAE()

        try:
            ckpt = torch.load(pretrain_path, map_location='cpu')
            # Map weights from the .pth to the base model
            base.load_state_dict(ckpt, strict=False) 
            print("✅ Pretrained weights loaded successfully")
        except Exception as e:
            print(f"⚠️ Training from scratch or partial load: {e}")

        # Storing components in a ModuleDict for organized access
        self.encoder = nn.ModuleDict({
            's1': base.stage1,
            's2': base.stage2,
            's3p': base.stage3_proj,
            'tr': base.transformer,
            'fs': base.fusion,
            'p1': base.proj1,
            'p2': base.proj2
        })
        
        # ✅ Explicitly register pos_embed so it moves to GPU with the model
        self.pos_embed = base.pos_embed 

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        f1_raw = self.encoder['s1'](x)
        f2_raw = self.encoder['s2'](f1_raw)
        s3_feat = self.encoder['s3p'](f2_raw)

        # Transformer Processing
        b, c, h, w = s3_feat.shape
        tokens = s3_feat.flatten(2).transpose(1, 2)
        
        # ✅ Critical: Add the Positional Embeddings before Transformer
        tokens = tokens + self.pos_embed
        
        s3_out = self.encoder['tr'](tokens).transpose(1, 2).view(b, c, h, w)

        # Fusion logic
        f1 = self.encoder['p1'](f1_raw)
        f2 = self.encoder['p2'](f2_raw)
        fused_map = self.encoder['fs'](f1, f2, s3_out)

        logits = self.classifier(fused_map)
        return logits, fused_map


# --- 2. TRAINER --- (Same as your original code)
class FractureTrainer:
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.5]).to(device))

    def get_optimizer(self, lr, mode='heads_only'):
        if mode == 'heads_only':
            return optim.AdamW(self.model.classifier.parameters(), lr=lr)
        else:
            return optim.AdamW([
                {'params': self.model.encoder.parameters(), 'lr': lr * 0.1},
                {'params': [self.model.pos_embed], 'lr': lr * 0.1}, # Include pos_embed in fine-tuning
                {'params': self.model.classifier.parameters(), 'lr': lr}
            ])

    def train_epoch(self, optimizer, scaler, use_amp):
        self.model.train()
        total_loss = 0
        for imgs, labels in tqdm(self.train_loader, leave=False):
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                logits, _ = self.model(imgs)
                loss = self.criterion(logits, labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss = 0
        for imgs, labels in self.val_loader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            logits, _ = self.model(imgs)
            loss = self.criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        return np.array(all_preds), np.array(all_labels), total_loss / len(self.val_loader)


# --- 3. MAIN ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # ✅ Set your Desktop path here correctly
    # Replace 'YourUserName' with your actual Windows username
    DATA_PATH = r"C:\Users\Altamash\Desktop\finetune_data" 
    
    MEAN, STD = 0.2718, 0.2290

    train_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([MEAN], [STD])
    ])

    val_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([MEAN], [STD])
    ])

    # Load and Split
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: Path {DATA_PATH} not found!")
        return

    full_dataset = datasets.ImageFolder(DATA_PATH)
    targets = full_dataset.targets
    train_idx, val_idx = train_test_split(
        range(len(targets)), test_size=0.2, stratify=targets, random_state=42
    )

    train_set = Subset(datasets.ImageFolder(DATA_PATH, transform=train_transform), train_idx)
    val_set = Subset(datasets.ImageFolder(DATA_PATH, transform=val_transform), val_idx)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    model = FractureNet().to(device)
    trainer = FractureTrainer(model, train_loader, val_loader, device)

    # --- STAGE 1: WARMUP ---
    print("\n🔥 STAGE 1: HEAD WARMUP")
    for p in model.encoder.parameters(): p.requires_grad = False
    model.pos_embed.requires_grad = False

    optimizer = trainer.get_optimizer(1e-3, 'heads_only')
    for epoch in range(5):
        loss = trainer.train_epoch(optimizer, scaler, use_amp)
        print(f"Warmup Epoch {epoch + 1} | Loss: {loss:.4f}")

    # --- STAGE 2: FULL FINETUNE ---
    print("\n🔥 STAGE 2: FULL FINETUNE")
    for p in model.parameters(): p.requires_grad = True

    optimizer = trainer.get_optimizer(1e-4, 'full')
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)

    best_f1 = 0
    for epoch in range(50):
        train_loss = trainer.train_epoch(optimizer, scaler, use_amp)
        preds, labels, val_loss = trainer.evaluate()
        f1 = f1_score(labels, preds)
        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "best_fracture_model.pth")
            print("⭐ Best model saved")
        scheduler.step()

if __name__ == "__main__":
    main()