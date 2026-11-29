import torch
import torch.nn as nn
import torch.nn.functional as F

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


class DinoV2Age(nn.Module):
    """B2: DINOv2 ViT-S/14 genérico (auto-supervisionado em LVD-142M, sem nenhum rótulo de idade; timm,
    Apache-2.0) com nova cabeça: 101 logits (DEX) ou 1 saída (regressão). O fine-tuning o especializa em idade.
    .features = backbone; .stages = blocos do transformer liberáveis na fase 2; .classifier = cabeça."""
    TIMM_NAME = "vit_small_patch14_dinov2.lvd142m"

    def __init__(self, head="dex", pretrained=True, img_size=126):
        super().__init__()
        import timm
        self.features = timm.create_model(self.TIMM_NAME, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.stages = self.features.blocks                  # 12 blocos do transformer
        self.stage_extras = [self.features.norm]             # LayerNorm final: liberada junto com os blocos
        out = N_AGES if head == "dex" else 1
        self.classifier = nn.Sequential(nn.Linear(self.features.num_features, 512), nn.GELU(), nn.Dropout(0.3),
                                        nn.Linear(512, out))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, pretrained=False, cfg=None):
    """Modelo da Solução B a partir do nome (B1, B2-reg, B2-dex): usado na demo e no benchmark."""
    if name == "B1":
        return SimpleCNN()
    return DinoV2Age(name.split("-")[1], pretrained, img_size=input_size(name, cfg))


def input_size(name, cfg):
    """Lado da entrada: 112 px na B1; na B2 (DINOv2), múltiplo de 14 (o tamanho do patch)."""
    return cfg["deep"]["dinov2"]["input"] if name.startswith("B2") else cfg["deep"]["input"]


def freeze_backbone(m, n_trainable_blocks=0):
    """Fase 1: n=0 (só a cabeça treina). Fase 2: libera os n últimos blocos do backbone (m.stages)."""
    for p in m.features.parameters():
        p.requires_grad = False
    if n_trainable_blocks > 0:
        stages = getattr(m, "stages", m.features)
        for blk in list(stages[-n_trainable_blocks:]) + list(getattr(m, "stage_extras", [])):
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
