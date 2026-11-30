"""DINOv2 ViT-B/14 Reference and frozen-backbone Adapted classifiers."""
import torch
from torch import nn

class TinySmokeBackbone(nn.Module):
    """CPU-only integration test: intentionally NOT a scientific backbone."""
    num_features=24
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,12,3,stride=2,padding=1),nn.ReLU(),
                               nn.Conv2d(12,24,3,stride=2,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
    def forward(self,x):return self.net(x).flatten(1)

def build_backbone(cfg, load_pretrained=True):
    model_cfg=cfg['model'];name=model_cfg['name']
    if name=='tiny_smoke':return TinySmokeBackbone()
    if name!='vit_base_patch14_dinov2.lvd142m':
        raise ValueError('Expected DINOv2 ViT-B/14: vit_base_patch14_dinov2.lvd142m')
    try:import timm
    except ImportError as exc:raise ImportError('Install timm to use DINOv2') from exc
    try:
        backbone=timm.create_model(name,pretrained=bool(load_pretrained),num_classes=0,
                                   img_size=int(cfg['data']['image_size']))
    except Exception as exc:
        raise RuntimeError(f'Failed to create {name}. Check timm version, model registry, pretrained weight download/cache, and internet access.') from exc
    if not hasattr(backbone,'num_features'):raise RuntimeError('DINOv2 backbone missing num_features')
    return backbone

class VisionClassifier(nn.Module):
    def __init__(self,backbone,hidden=256,dropout=.25,freeze_backbone=False):
        super().__init__()
        self.backbone=backbone
        self.freeze_backbone=bool(freeze_backbone)
        if self.freeze_backbone:
            for p in self.backbone.parameters():p.requires_grad_(False)
            self.backbone.eval()
        self.classifier=nn.Sequential(nn.Dropout(dropout),nn.Linear(backbone.num_features,hidden),
                                      nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,4))
    def train(self,mode=True):
        super().train(mode)
        if self.freeze_backbone:self.backbone.eval()
        return self
    def forward(self,images):
        if self.freeze_backbone:
            with torch.no_grad():features=self.backbone(images)
        else:features=self.backbone(images)
        if features.ndim!=2:raise RuntimeError(f'Expected pooled [batch,channels] features; got {tuple(features.shape)}')
        return self.classifier(features)

class ReferenceViT(VisionClassifier):
    def __init__(self,backbone,hidden=256,dropout=.25):
        super().__init__(backbone,hidden,dropout,freeze_backbone=False)

class AdaptedViT(VisionClassifier):
    def __init__(self,backbone,hidden=256,dropout=.25):
        super().__init__(backbone,hidden,dropout,freeze_backbone=True)

def make_model(cfg,role='reference',hp=None,backbone_weights=None,pretrained=True):
    hp=hp or {};backbone=build_backbone(cfg,load_pretrained=pretrained and backbone_weights is None)
    if backbone_weights is not None:backbone.load_state_dict(backbone_weights,strict=True)
    cls=AdaptedViT if role=='adapted' else ReferenceViT
    return cls(backbone,hidden=int(hp.get('hidden',cfg['model']['hidden'])),
               dropout=float(hp.get('dropout',cfg['model']['dropout'])))

def load_checkpoint(cfg,path,role='reference',hp=None):
    # No pretrained weight download on checkpoint reload.
    model=make_model(cfg,role=role,hp=hp,pretrained=False)
    state=torch.load(path,weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'],strict=True)
    return model

def extract_reference_backbone(path):
    state=torch.load(path,weights_only=True,map_location='cpu')['model']
    return {k[len('backbone.'):]:v for k,v in state.items() if k.startswith('backbone.')}
