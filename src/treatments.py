"""Transfer-learning treatments defined over real network layer groups.

T1 (``t1_frozen``): linear probe - only ``model.get_classifier()`` is trained.
T2 (``t2_unfreeze_25``): the last 25% of backbone layer groups (blocks) plus
    the classifier are trained.
T3 (``t3_full``): every parameter is trained.

Layer groups come from timm's fine-grained ``group_matcher`` (stem, each
block, final conv), with a stage/block regex fallback for models whose
matcher is too coarse (RepViT exposes only 2 groups).
"""

import math
import re
from typing import Dict, List

import torch.nn as nn
from timm.models import group_parameters
from torch.nn.modules.batchnorm import _BatchNorm

TREATMENT_ALIASES = {
    "t1": "t1_frozen", "t1_frozen": "t1_frozen", "feature_extractor": "t1_frozen",
    "t2": "t2_unfreeze_25", "t2_unfreeze_25": "t2_unfreeze_25", "partial": "t2_unfreeze_25",
    "t3": "t3_full", "t3_full": "t3_full", "full": "t3_full",
}
MIN_GROUPS = 6
_FALLBACK_UNIT = re.compile(r"^(stem[^.]*|patch_embed[^.]*|stages\.\d+\.downsample|stages\.\d+\.blocks\.\d+|[^.]+)")


def _head_param_ids(model: nn.Module) -> set:
    return {id(p) for p in model.get_classifier().parameters()}


def backbone_layer_groups(model: nn.Module) -> List[List[str]]:
    """Ordered (input -> output) parameter-name groups of the backbone, head excluded."""
    head_ids = _head_param_ids(model)
    names = [n for n, p in model.named_parameters() if id(p) not in head_ids]
    name_set = set(names)

    groups: List[List[str]] = []
    if hasattr(model, "group_matcher"):
        grouped = group_parameters(model, model.group_matcher(coarse=False))
        groups = [[n for n in grouped[k] if n in name_set] for k in sorted(grouped)]
        groups = [g for g in groups if g]
    if len(groups) < MIN_GROUPS:
        ordered: Dict[str, List[str]] = {}
        for n in names:
            ordered.setdefault(_FALLBACK_UNIT.match(n).group(1), []).append(n)
        groups = list(ordered.values())
    return groups


def apply_treatment(model: nn.Module, treatment: str, unfreeze_fraction: float = 0.25) -> Dict:
    """Set ``requires_grad`` according to the treatment and describe the result."""
    canonical = TREATMENT_ALIASES.get(treatment)
    if canonical is None:
        raise ValueError(f"Unknown treatment '{treatment}'. Expected one of {sorted(set(TREATMENT_ALIASES.values()))}")

    groups = backbone_layer_groups(model)
    head_ids = _head_param_ids(model)
    params = dict(model.named_parameters())

    if canonical == "t3_full":
        n_unfrozen = len(groups)
    elif canonical == "t2_unfreeze_25":
        n_unfrozen = math.ceil(unfreeze_fraction * len(groups))
    else:
        n_unfrozen = 0

    trainable = {n for g in groups[len(groups) - n_unfrozen:] for n in g} if n_unfrozen else set()
    for name, p in params.items():
        p.requires_grad = (id(p) in head_ids) or (name in trainable)

    return {
        "treatment": canonical,
        "n_backbone_groups": len(groups),
        "unfrozen_backbone_groups": n_unfrozen,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }


def set_frozen_norm_eval(model: nn.Module) -> None:
    """Put BatchNorm layers whose parameters are all frozen in eval mode.

    Call after ``model.train()`` every epoch: otherwise frozen layers would
    still update their running statistics and the backbone would not truly be
    frozen.
    """
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            own = list(module.parameters(recurse=False))
            if own and not any(p.requires_grad for p in own):
                module.eval()
