import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

N_AGES = 101                                   # DEX: classes de 0 a 100 anos
AGES = torch.arange(N_AGES, dtype=torch.float32)


class SimpleCNN(nn.Module):
    """B1: 5 blocos [conv-BN-ReLU x2 + maxpool] (16..256 canais) + pooling global + FC."""
    def __init__(self, out_dim=1):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        chans = [3, 16, 32, 64, 128, 256]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(chans, chans[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, out_dim))

    def forward(self, x):
        return self.head(self.features(x))


def build_mobilenet(head="dex", pretrained=True):
    """B2: MobileNetV3-Large (ImageNet) com nova cabeça: 101 logits (DEX) ou 1 saída (regressão)."""
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.mobilenet_v3_large(weights=w)
    out = N_AGES if head == "dex" else 1
    m.classifier = nn.Sequential(nn.Linear(960, 512), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(512, out))
    return m


def freeze_backbone(m, n_trainable_blocks=0):
    """Fase 1: n=0 (só a cabeça treina). Fase 2: libera os n últimos blocos de m.features."""
    for p in m.features.parameters():
        p.requires_grad = False
    if n_trainable_blocks > 0:
        for blk in m.features[-n_trainable_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True


def train_mode(m):
    """Chamar no início de cada época: BatchNorm de camadas congeladas fica em eval
    (requires_grad=False não impede a atualização das médias móveis da BN)."""
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and not mod.weight.requires_grad:
            mod.eval()


def dex_loss(logits, age, sigma=2.0, lam=0.1):
    """Entropia cruzada com rótulo gaussiano (σ anos) + λ·L1 no valor esperado."""
    ages = AGES.to(logits.device)
    target = torch.softmax(-(ages[None] - age[:, None]) ** 2 / (2 * sigma ** 2), dim=1)
    logp = F.log_softmax(logits, dim=1)
    ce = -(target * logp).sum(1).mean()
    expected = (logp.exp() * ages).sum(1)
    return ce + lam * F.l1_loss(expected, age)


def l1_loss(out, age):
    return F.l1_loss(out.squeeze(1), age)


@torch.no_grad()
def dex_predict(logits):
    p = logits.softmax(1)
    age = (p * AGES.to(p.device)).sum(1)       # valor esperado (DEX)
    p_adult = p[:, 18:].sum(1)                  # P(idade >= 18), direto da distribuição
    return age, p_adult
