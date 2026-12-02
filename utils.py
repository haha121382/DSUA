import os
import os.path as osp
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import Resize

from reid import datasets
from reid.utils.data import transforms as T
from reid.utils.data.preprocessor import Preprocessor
from reid.utils.data.cross_modality import (
    PairedCrossModalityDataset,
    PairedIdentitySampler,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_dataset_root(data_dir: str, dataset_name: str) -> str:
    """Resolve dataset directory path under data_dir across common naming conventions."""
    candidates = [osp.join(data_dir, dataset_name)]
    low = dataset_name.lower()
    if 'sysu' in low:
        candidates.extend([
            osp.join(data_dir, 'SYSU-MM01'),
            osp.join(data_dir, 'sysu'),
            osp.join(data_dir, 'sysu_v2'),
        ])
    elif 'regdb' in low:
        candidates.extend([
            osp.join(data_dir, 'RegDB'),
            osp.join(data_dir, 'regdb'),
            osp.join(data_dir, 'regdb_v2'),
        ])
    elif 'llcm' in low:
        candidates.extend([
            osp.join(data_dir, 'LLCM'),
            osp.join(data_dir, 'llcm'),
            osp.join(data_dir, 'llcm_v2'),
        ])
    candidates.append(data_dir)

    for cand in candidates:
        if osp.isdir(cand) and (
            osp.isfile(osp.join(cand, 'meta.json'))
            or osp.isdir(osp.join(cand, 'exp'))
            or osp.isdir(osp.join(cand, 'idx'))
            or osp.isdir(osp.join(cand, 'raw'))
        ):
            return cand
    return osp.join(data_dir, dataset_name)


def get_data(
    source_name: str,
    split_id: int,
    data_dir: str,
    height: int,
    width: int,
    batch_size: int,
    workers: int = 4,
    combine: bool = True,
    num_instances: int = 4,
    target_name: str = None,
    target_data_dir: str = None,
):
    """Build source/target datasets, clean centroid loaders, and identity-matched pair loader."""
    src_root = resolve_dataset_root(data_dir, source_name)
    source_set = datasets.create(source_name, src_root, num_val=0.1, split_id=split_id)
    num_classes = source_set.num_trainval_ids if combine else source_set.num_train_ids

    if target_name is None or (
        target_name.lower() == source_name.lower()
        and (target_data_dir is None or target_data_dir == data_dir)
    ):
        target_set = source_set
    else:
        tgt_base = target_data_dir if target_data_dir else data_dir
        tgt_root = resolve_dataset_root(tgt_base, target_name)
        target_set = datasets.create(target_name, tgt_root, num_val=0.1, split_id=split_id)
    class_tgt = target_set.num_trainval_ids if combine else target_set.num_train_ids

    normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    clean_norm_transform = T.Compose([
        Resize((height, width)),
        T.ToTensor(),
        normalize,
    ])
    raw_pair_transform = T.Compose([
        Resize((height, width)),
        T.ToTensor(),
    ])

    rgb_centroid_loader = DataLoader(
        Preprocessor(source_set.train_rgb, root=source_set.images_dir, transform=clean_norm_transform),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        pin_memory=True,
    )
    ir_centroid_loader = DataLoader(
        Preprocessor(source_set.train_ir, root=source_set.images_dir, transform=clean_norm_transform),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        pin_memory=True,
    )

    paired_dataset = PairedCrossModalityDataset(
        source_set.train_rgb,
        source_set.train_ir,
        root=source_set.images_dir,
        transform=raw_pair_transform,
    )
    paired_sampler = PairedIdentitySampler(
        paired_dataset, batch_size=batch_size, num_instances=num_instances
    )
    paired_train_loader = DataLoader(
        paired_dataset,
        batch_size=batch_size,
        sampler=paired_sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
    )

    return (
        source_set,
        target_set,
        num_classes,
        class_tgt,
        rgb_centroid_loader,
        ir_centroid_loader,
        paired_train_loader,
    )


def forward_feature(net: nn.Module, inputs: torch.Tensor, modal: int = 1) -> torch.Tensor:
    """Extract feature embeddings from two-stream or single-stream ReID networks."""
    try:
        out = net(inputs, modal=modal)
    except TypeError:
        out = net(inputs)
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


@torch.no_grad()
def build_centroid_banks(
    net: nn.Module,
    rgb_loader: DataLoader,
    ir_loader: DataLoader,
    device: torch.device,
):
    """Construct fixed modality-specific centroid banks C_RGB and C_ir (Section 3.3, p. 9).

    Averages L2-normalized clean features per training identity within each modality.
    """
    net.eval()

    def _compute_bank(loader: DataLoader, modal: int) -> torch.Tensor:
        feat_sums = {}
        feat_counts = defaultdict(int)
        for imgs, _, pids, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            feats = forward_feature(net, imgs, modal=modal)
            feats_norm = F.normalize(feats.float(), p=2, dim=1)
            for feat_vec, pid in zip(feats_norm, pids):
                p = int(pid)
                if p not in feat_sums:
                    feat_sums[p] = feat_vec.detach().clone()
                else:
                    feat_sums[p].add_(feat_vec.detach())
                feat_counts[p] += 1

        sorted_pids = sorted(feat_sums.keys())
        centroids = [feat_sums[p] / float(feat_counts[p]) for p in sorted_pids]
        return torch.stack(centroids, dim=0).to(device)

    print(">> Extracting clean training features to construct fixed centroid banks C_RGB and C_ir...")
    c_rgb = _compute_bank(rgb_loader, modal=1)
    c_ir = _compute_bank(ir_loader, modal=2)
    print(f">> Built centroid banks: C_RGB={tuple(c_rgb.shape)}, C_ir={tuple(c_ir.shape)}")
    return c_rgb, c_ir


def load_model_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load victim ReID checkpoint supporting standard AGW/DDAG/DEEN/Open-ReID formats."""
    if not checkpoint_path:
        return model
    if not osp.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, nn.Module):
        return ckpt.to(device)

    if isinstance(ckpt, dict):
        for key in ('state_dict', 'net', 'model'):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break

    model_dict = model.state_dict()
    filtered = {}
    for k, v in ckpt.items():
        clean_k = k[7:] if k.startswith('module.') else k
        if clean_k in model_dict and model_dict[clean_k].shape == v.shape:
            filtered[clean_k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    non_cls_missing = [k for k in missing if 'classifier' not in k and 'out_att' not in k]
    if non_cls_missing:
        print(f"[Warning] {len(non_cls_missing)} backbone keys not matched in {checkpoint_path}")
    return model


def calDist(qFeat: torch.Tensor, gFeat: torch.Tensor) -> torch.Tensor:
    """Compute squared Euclidean distance matrix between query and gallery features."""
    m, n = qFeat.size(0), gFeat.size(0)
    x = qFeat.view(m, -1)
    y = gFeat.view(n, -1)
    dist_m = (
        torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n)
        + torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    )
    dist_m.addmm_(x, y.t(), beta=1.0, alpha=-2.0)
    return dist_m.clamp(min=0.0)
