import argparse
import os
import os.path as osp
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from MI_SGD import MI_SGD
from reid import datasets, models
from reid.evaluators import Evaluator, evaluate_cross_modality
from reid.loss.uadl import (
    UnifiedAdversarialDistortionLoss,
    modality_swap_and_grayscale,
)
from reid.utils.data import transforms as T
from reid.utils.data.preprocessor import Preprocessor
from reid.utils.meters import AverageMeter
from utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_centroid_banks,
    calDist,
    forward_feature,
    get_data,
    load_model_checkpoint,
)

INTERP_MODE = "bilinear"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resize_perturbation(delta: torch.Tensor, target_hw) -> torch.Tensor:
    """Resize universal perturbation delta (3, h, w) to input spatial size (1, 3, H, W)
    via bilinear interpolation (Sections 3.1 & 3.3).
    """
    delta_4d = delta.unsqueeze(0)
    if tuple(delta.shape[-2:]) == tuple(target_hw):
        return delta_4d
    return F.interpolate(
        delta_4d, size=tuple(target_hw), mode=INTERP_MODE, align_corners=False
    )


@torch.no_grad()
def select_reference_centroids(
    net: nn.Module,
    clean_inputs: torch.Tensor,
    centroid_bank: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    modal: int,
):
    """Select highest- and lowest-scoring centroids from a fixed modality bank using
    L2-normalized clean features without requiring ground-truth query labels (Section 3.3).
    """
    norm_inputs = (clean_inputs - mean) / std
    clean_feat = forward_feature(net, norm_inputs, modal=modal)
    feat_norm = F.normalize(clean_feat.float(), p=2, dim=1)
    bank_norm = F.normalize(centroid_bank.float(), p=2, dim=1)
    scores = torch.mm(feat_norm, bank_norm.t())  # (N, K)
    pos_idx = scores.argmax(dim=1)
    neg_idx = scores.argmin(dim=1)
    return centroid_bank[pos_idx], centroid_bank[neg_idx]


def process_stage1_branch(
    net: nn.Module,
    inputs: torch.Tensor,
    perturbation: torch.Tensor,
    cross_centroid_bank: torch.Tensor,
    loss_fn,
    branch_momentum: torch.Tensor,
    beta: float,
    alpha: float,
    max_eps: float,
    mean: torch.Tensor,
    std: torch.Tensor,
    modal: int,
    active: bool = True,
):
    """Execute one modality update step in Stage I (Eqs. 1-8, Algorithm 1 lines 9-16).

    Computes the modality-specific angular loss against the cross-modality centroid selected
    from clean features, updates the branch momentum state Delta_t, and returns the
    stop-gradient lookahead perturbation state while keeping the identity gradient path to delta.
    """
    if not active:
        return torch.zeros((), device=inputs.device), perturbation, branch_momentum

    c_pos, _ = select_reference_centroids(
        net, inputs, cross_centroid_bank, mean, std, modal=modal
    )
    resized_delta = resize_perturbation(perturbation, inputs.shape[-2:])
    perturbed = torch.clamp(inputs + resized_delta, 0.0, 1.0)
    norm_perturbed = (perturbed - mean) / std
    feat_adv = forward_feature(net, norm_perturbed, modal=modal)
    loss_branch = loss_fn(feat_adv, c_pos)

    grad_branch = torch.autograd.grad(loss_branch, perturbation, retain_graph=True)[0]
    branch_momentum = beta * branch_momentum + (1.0 - beta) * grad_branch.detach()
    # Stop-gradient lookahead step (Section 3.3, Eqs. 4 & 8)
    next_perturbation = torch.clamp(
        perturbation - alpha * branch_momentum.sign().detach(), -max_eps, max_eps
    )
    return loss_branch, next_perturbation, branch_momentum


def process_stage2_mix(
    net: nn.Module,
    rgb_reserved: torch.Tensor,
    ir_reserved: torch.Tensor,
    perturbation_step2: torch.Tensor,
    rgb_centroids: torch.Tensor,
    ir_centroids: torch.Tensor,
    uadl: UnifiedAdversarialDistortionLoss,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Execute Stage II Mixed-Modality Ranking Refinement (Eqs. 9-13, 23-24)."""
    # Equal-weight element-wise averaging, Eq. (9)
    x_mix = 0.5 * (rgb_reserved + ir_reserved)

    with torch.no_grad():
        norm_mix = (x_mix - mean) / std
        f_mix = forward_feature(net, norm_mix, modal=3)
        f_mix_norm = F.normalize(f_mix.float(), p=2, dim=1)

        rgb_scores = torch.mm(f_mix_norm, F.normalize(rgb_centroids.float(), p=2, dim=1).t())
        ir_scores = torch.mm(f_mix_norm, F.normalize(ir_centroids.float(), p=2, dim=1).t())

        c_rgb_pos = rgb_centroids[rgb_scores.argmax(dim=1)]
        c_rgb_neg = rgb_centroids[rgb_scores.argmin(dim=1)]
        c_ir_pos = ir_centroids[ir_scores.argmax(dim=1)]
        c_ir_neg = ir_centroids[ir_scores.argmin(dim=1)]

        # Mixed positive and negative reference proxies, Eqs. (11)-(12)
        c_mix_pos = 0.5 * (c_rgb_pos + c_ir_pos)
        c_mix_neg = 0.5 * (c_rgb_neg + c_ir_neg)

    resized_delta2 = resize_perturbation(perturbation_step2, x_mix.shape[-2:])
    pert_mix = torch.clamp(x_mix + resized_delta2, 0.0, 1.0)
    norm_pert_mix = (pert_mix - mean) / std
    f_mix_adv = forward_feature(net, norm_pert_mix, modal=3)
    return uadl.loss_mix(f_mix_adv, c_mix_pos, c_mix_neg)


def train_DSUA(
    paired_loader: DataLoader,
    net: nn.Module,
    noise: torch.Tensor,
    epoch: int,
    optimizer: MI_SGD,
    rgb_centroids: torch.Tensor,
    ir_centroids: torch.Tensor,
    uadl: UnifiedAdversarialDistortionLoss,
    delta_rgb: torch.Tensor,
    delta_ir: torch.Tensor,
    alpha: float,
    max_eps: float,
    args,
    device: torch.device,
):
    """Train universal perturbation for one epoch following Algorithm 1."""
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_rgb = AverageMeter()
    losses_ir = AverageMeter()
    losses_mix = AverageMeter()

    net.eval()
    noise.requires_grad_(True)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    end = time.time()
    for i, (input_rgb, input_ir, _) in enumerate(paired_loader):
        if args.num_batches is not None and i >= args.num_batches:
            break

        data_time.update(time.time() - end)
        input_rgb = input_rgb.to(device, non_blocking=True)
        input_ir = input_ir.to(device, non_blocking=True)

        if input_rgb.size(0) < 2 and not args.single_stage:
            continue

        # Step 1: Cross-modality augmentation prior to subset partitioning (Section 3.4)
        input_rgb, input_ir = modality_swap_and_grayscale(
            input_rgb,
            input_ir,
            p_gray=args.gray_prob,
            p_swap=args.swap_prob,
        )

        # Step 2: Partition into disjoint subsets B^(a) and B^(b)
        if args.single_stage:
            rgb_a, ir_a = input_rgb, input_ir
            rgb_b, ir_b = None, None
        else:
            half = input_rgb.size(0) // 2
            rgb_a, rgb_b = input_rgb[:half], input_rgb[half:]
            ir_a, ir_b = input_ir[:half], input_ir[half:]

        optimizer.zero_grad()

        if args.schedule == "alternating":
            # Stage I: Modality-Alternating Updates (RGB -> IR)
            loss_rgb, delta_prime, delta_rgb = process_stage1_branch(
                net=net,
                inputs=rgb_a,
                perturbation=noise,
                cross_centroid_bank=ir_centroids,
                loss_fn=uadl.loss_rgb,
                branch_momentum=delta_rgb,
                beta=args.beta,
                alpha=alpha,
                max_eps=max_eps,
                mean=mean,
                std=std,
                modal=1,
                active=(args.lambda_rgb > 0.0),
            )
            loss_ir, delta_double_prime, delta_ir = process_stage1_branch(
                net=net,
                inputs=ir_a,
                perturbation=delta_prime,
                cross_centroid_bank=rgb_centroids,
                loss_fn=uadl.loss_ir,
                branch_momentum=delta_ir,
                alpha=alpha,
                beta=args.beta,
                max_eps=max_eps,
                mean=mean,
                std=std,
                modal=2,
                active=(args.lambda_ir > 0.0),
            )
        else:
            # Joint schedule ablation (Table 8): simultaneous gradients at delta_t
            if args.lambda_rgb > 0.0:
                c_ir_pos, _ = select_reference_centroids(
                    net, rgb_a, ir_centroids, mean, std, modal=1
                )
                pert_rgb = torch.clamp(
                    rgb_a + resize_perturbation(noise, rgb_a.shape[-2:]), 0.0, 1.0
                )
                f_rgb_adv = forward_feature(net, (pert_rgb - mean) / std, modal=1)
                loss_rgb = uadl.loss_rgb(f_rgb_adv, c_ir_pos)
            else:
                loss_rgb = torch.zeros((), device=device)

            if args.lambda_ir > 0.0:
                c_rgb_pos, _ = select_reference_centroids(
                    net, ir_a, rgb_centroids, mean, std, modal=2
                )
                pert_ir = torch.clamp(
                    ir_a + resize_perturbation(noise, ir_a.shape[-2:]), 0.0, 1.0
                )
                f_ir_adv = forward_feature(net, (pert_ir - mean) / std, modal=2)
                loss_ir = uadl.loss_ir(f_ir_adv, c_rgb_pos)
            else:
                loss_ir = torch.zeros((), device=device)
            delta_double_prime = noise

        # Stage II: Mixed-Modality Ranking Refinement
        if (not args.single_stage) and args.lambda_mix > 0.0:
            loss_mix = process_stage2_mix(
                net=net,
                rgb_reserved=rgb_b,
                ir_reserved=ir_b,
                perturbation_step2=delta_double_prime,
                rgb_centroids=rgb_centroids,
                ir_centroids=ir_centroids,
                uadl=uadl,
                mean=mean,
                std=std,
            )
        else:
            loss_mix = torch.zeros((), device=device)

        # Outer MI-SGD update on initial shared perturbation delta_t (Eqs. 14, 15, 26)
        total_loss = uadl.combine(loss_rgb, loss_ir, loss_mix)
        total_loss.backward()
        optimizer.step()

        losses.update(total_loss.item())
        losses_rgb.update(loss_rgb.item())
        losses_ir.update(loss_ir.item())
        losses_mix.update(loss_mix.item())

        batch_time.update(time.time() - end)
        end = time.time()

        if args.print_freq > 0 and i % args.print_freq == 0:
            print(
                f"Train: [{epoch + 1}/{args.epoch}][{i}/{len(paired_loader)}]\t"
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"L_total {losses.val:.4f} ({losses.avg:.4f})\t"
                f"L_RGB {losses_rgb.val:.4f}\t"
                f"L_ir {losses_ir.val:.4f}\t"
                f"L_mix {losses_mix.val:.4f}\t"
                f"||delta||_inf {noise.abs().max().item() * 255.0:.2f}/255"
            )

    noise.requires_grad_(False)
    return losses.avg, noise, delta_rgb, delta_ir


@torch.no_grad()
def extract_split_features(
    samples,
    images_dir: str,
    net: nn.Module,
    modal: int,
    height: int,
    width: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    perturbation: torch.Tensor = None,
):
    """Extract L2-normalized features for a list of samples (optionally adding perturbation)."""
    raw_transform = T.Compose([
        T.RectScale(height, width),
        T.ToTensor(),
    ])
    loader = DataLoader(
        Preprocessor(samples, root=images_dir, transform=raw_transform),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        pin_memory=True,
    )
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    resized_delta = None
    if perturbation is not None:
        resized_delta = resize_perturbation(perturbation.to(device), (height, width))

    feats_dict = {}
    for imgs, fnames, _, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        if resized_delta is not None:
            imgs = torch.clamp(imgs + resized_delta, 0.0, 1.0)
        norm_imgs = (imgs - mean) / std
        feats = forward_feature(net, norm_imgs, modal=modal)
        feats = F.normalize(feats.float(), p=2, dim=1).cpu()
        for fname, fvec in zip(fnames, feats):
            feats_dict[fname] = fvec
    return feats_dict


@torch.no_grad()
def evaluate_direction(
    dataset,
    dataset_name: str,
    net: nn.Module,
    perturbation: torch.Tensor,
    direction: str,
    args,
    device: torch.device,
    tag: str = "Attacked",
):
    """Evaluate Rank-1, Rank-10, Rank-20, and mAP for one retrieval direction."""
    net.eval()
    is_native = getattr(dataset, "is_native", False)
    has_random_gallery = is_native and ("sysu" in dataset_name.lower() or "llcm" in dataset_name.lower())
    num_trials = args.num_trials if has_random_gallery else 1

    # Gather full query and candidate gallery sets once so 10-trial evaluation reuses features
    q_full, g_full, q_modal, g_modal = dataset.get_eval_split(
        direction=direction, mode=args.sysu_mode, trial=0, single_shot_gallery=False
    )

    q_feats_map = extract_split_features(
        q_full,
        dataset.images_dir,
        net,
        modal=q_modal,
        height=args.height,
        width=args.width,
        batch_size=args.batch_size,
        workers=args.workers,
        device=device,
        perturbation=perturbation,
    )
    g_feats_map = extract_split_features(
        g_full,
        dataset.images_dir,
        net,
        modal=g_modal,
        height=args.height,
        width=args.width,
        batch_size=args.batch_size,
        workers=args.workers,
        device=device,
        perturbation=None,  # Gallery images remain fixed and unperturbed
    )

    cmc_sum = None
    map_sum = 0.0
    evaluator = Evaluator(net, args.print_freq)

    for trial in range(num_trials):
        query_list, gallery_list, _, _ = dataset.get_eval_split(
            direction=direction,
            mode=args.sysu_mode,
            trial=trial,
            single_shot_gallery=has_random_gallery,
        )
        q_mat = torch.stack([q_feats_map[item[0]] for item in query_list], dim=0).to(device)
        g_mat = torch.stack([g_feats_map[item[0]] for item in gallery_list], dim=0).to(device)
        dist_mat = calDist(q_mat, g_mat)

        if is_native:
            q_pids = [item[1] for item in query_list]
            g_pids = [item[1] for item in gallery_list]
            q_cams = [item[2] for item in query_list]
            g_cams = [item[2] for item in gallery_list]
            cmc_vec, mAP = evaluate_cross_modality(
                dist_mat,
                q_pids,
                g_pids,
                q_cams,
                g_cams,
                dataset_name=dataset_name,
                max_rank=20,
            )
        else:
            res = evaluator.evaMat(dist_mat, query_list, gallery_list, verbose=False)
            cmc_vec, mAP = res.score[:20], float(res.map)

        cmc_sum = cmc_vec if cmc_sum is None else (cmc_sum + cmc_vec)
        map_sum += mAP

    cmc_avg = cmc_sum / float(num_trials)
    map_avg = map_sum / float(num_trials)

    dir_label = (
        "Visible -> Infrared/Thermal"
        if direction == "vis2ir"
        else "Infrared/Thermal -> Visible"
    )
    r1 = cmc_avg[0] * 100.0
    r10 = cmc_avg[min(9, len(cmc_avg) - 1)] * 100.0
    r20 = cmc_avg[min(19, len(cmc_avg) - 1)] * 100.0
    print(
        f"[{tag}] {dataset_name} ({dir_label}, {num_trials} trial(s)): "
        f"Rank-1: {r1:.2f}% | Rank-10: {r10:.2f}% | Rank-20: {r20:.2f}% | mAP: {map_avg * 100.0:.2f}%"
    )
    return {"r1": r1, "r10": r10, "r20": r20, "mAP": map_avg * 100.0}


def evaluate_all_directions(
    dataset,
    dataset_name: str,
    net: nn.Module,
    perturbation: torch.Tensor,
    directions,
    args,
    device: torch.device,
    tag: str = "Attacked",
):
    results = {}
    for d in directions:
        results[d] = evaluate_direction(
            dataset, dataset_name, net, perturbation, d, args, device, tag=tag
        )
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="DSUA: Dual-Stage Universal Adversarial Attack against Cross-Modality Person Re-ID"
    )
    # Dataset & Model options
    parser.add_argument("--data", type=str, required=True, help="path to source dataset root")
    parser.add_argument("--data-target", type=str, default=None, help="optional path to target dataset root")
    parser.add_argument("-s", "--source", type=str, default="sysu_v2", choices=datasets.names(), help="source dataset")
    parser.add_argument("-t", "--target", type=str, default=None, choices=datasets.names(), help="target dataset for cross-dataset evaluation (default: same as --source)")
    parser.add_argument("-a", "--arch", type=str, default="AGW", help="source victim model architecture (AGW, DDAG, DEEN, HCLoss, MMN, resnet50)")
    parser.add_argument("--arch-test", "--arch2", dest="arch_test", type=str, default=None, help="target model architecture for cross-model evaluation (default: same as --arch)")
    parser.add_argument("--resume", type=str, default="", metavar="PATH", help="checkpoint path for source victim model")
    parser.add_argument("--resume2", type=str, default="", metavar="PATH", help="checkpoint path for target victim model (cross-model / cross-dataset)")
    parser.add_argument("--split", type=int, default=0, help="dataset split index (for RegDB trials 0..9 -> trial 1..10)")
    parser.add_argument("--combine-trainval", action="store_true", default=True, help="use full source training split")

    # Input & Perturbation spatial resolution
    parser.add_argument("--height", type=int, default=256, help="input image height")
    parser.add_argument("--width", type=int, default=128, help="input image width")
    parser.add_argument("--noise-height", type=int, default=None, help="perturbation spatial height h (default: height // 2)")
    parser.add_argument("--noise-width", type=int, default=None, help="perturbation spatial width w (default: width // 2)")

    # Optimization & DSUA hyperparameters (Section 4.1 defaults)
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=32, help="mini-batch size (default: 32)")
    parser.add_argument("--num-instances", type=int, default=4, help="number of visible-infrared pairs per identity in a mini-batch")
    parser.add_argument("--num_batches", "--num-batches", dest="num_batches", type=int, default=None, help="optional max batches per epoch")
    parser.add_argument("--epoch", type=int, default=5, help="number of training epochs (default: 5)")
    parser.add_argument("--max-eps", type=float, default=8.0, help="L_inf perturbation budget in [0, 255] pixel units (default: 8)")
    parser.add_argument("--alpha", type=float, default=None, help="step size in [0, 1] scale (default: (max_eps / 255) / 12)")
    parser.add_argument("--beta", type=float, default=0.8, help="Stage I branch momentum coefficient beta (default: 0.8)")
    parser.add_argument("--momentum", type=float, default=1.0, help="outer MI-SGD momentum (default: 1.0)")

    # UADL loss hyperparameters (Section 3.5 & 4.1 defaults)
    parser.add_argument("--mu1", type=float, default=1.0, help="visible angular margin mu_1 (default: 1.0)")
    parser.add_argument("--mu2", type=float, default=0.5, help="infrared angular margin mu_2 (default: 0.5)")
    parser.add_argument("--tau", type=float, default=0.05, help="Stage II softplus ranking temperature tau (default: 0.05)")
    parser.add_argument("--lambda-rgb", type=float, default=1.0, help="weight for L_RGB (default: 1.0)")
    parser.add_argument("--lambda-ir", type=float, default=1.0, help="weight for L_ir (default: 1.0)")
    parser.add_argument("--lambda-mix", type=float, default=1.0, help="weight for L_mix (default: 1.0)")

    # Cross-modality augmentation probabilities (Section 3.4 & 4.1 defaults)
    parser.add_argument("--gray-prob", type=float, default=0.1, help="visible grayscale conversion probability p1 (default: 0.1)")
    parser.add_argument("--swap-prob", type=float, default=0.1, help="modality swapping probability p2 (default: 0.1)")

    # Ablation & Schedule switches
    parser.add_argument("--schedule", type=str, default="alternating", choices=["alternating", "joint"], help="Stage I update schedule (Table 8)")
    parser.add_argument("--single-stage", action="store_true", help="disable Stage II mixed-modality refinement (Table 7)")

    # Evaluation & Persistence options
    parser.add_argument("--direction", type=str, default=None, choices=["both", "vis2ir", "ir2vis"], help="retrieval direction(s) to evaluate")
    parser.add_argument("--sysu-mode", type=str, default=None, choices=["all", "indoor"], help="override SYSU-MM01 search mode")
    parser.add_argument("--num-trials", type=int, default=10, help="number of gallery sampling trials where applicable (default: 10)")
    parser.add_argument("--eval-clean", action="store_true", help="evaluate clean baseline accuracy prior to attack")
    parser.add_argument("--eval-each-epoch", action="store_true", help="evaluate after every training epoch")
    parser.add_argument("--save-noise", type=str, default="", metavar="PATH", help="save learned universal perturbation tensor to file")
    parser.add_argument("--load-noise", type=str, default="", metavar="PATH", help="load pre-trained universal perturbation tensor")
    parser.add_argument("--eval-only", action="store_true", help="skip training and evaluate loaded perturbation")
    parser.add_argument("--workers", type=int, default=4, help="number of dataloader workers")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--print_freq", "--print-freq", dest="print_freq", type=int, default=10, help="logging interval")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_name = args.target if args.target else args.source
    arch_test = args.arch_test if args.arch_test else args.arch
    resume_test = args.resume2 if args.resume2 else args.resume

    is_transfer = (
        target_name.lower() != args.source.lower()
        or arch_test.lower() != args.arch.lower()
        or (args.resume2 and args.resume2 != args.resume)
    )
    if args.direction is None:
        # Section 4.1: source-model covers both directions; cross-model/cross-dataset use visible-query protocol
        eval_directions = ["vis2ir"] if is_transfer else ["vis2ir", "ir2vis"]
    elif args.direction == "both":
        eval_directions = ["vis2ir", "ir2vis"]
    else:
        eval_directions = [args.direction]

    (
        source_set,
        target_set,
        num_classes,
        class_tgt,
        rgb_centroid_loader,
        ir_centroid_loader,
        paired_train_loader,
    ) = get_data(
        source_name=args.source,
        split_id=args.split,
        data_dir=args.data,
        height=args.height,
        width=args.width,
        batch_size=args.batch_size,
        workers=args.workers,
        combine=args.combine_trainval,
        num_instances=args.num_instances,
        target_name=target_name,
        target_data_dir=args.data_target,
    )

    # Create and load source & target models (avoid unnecessary ImageNet download when checkpoint is supplied)
    model = models.create(
        args.arch, pretrained=(not bool(args.resume)), num_classes=num_classes
    ).to(device)
    model = load_model_checkpoint(model, args.resume, device)
    model.eval()

    if is_transfer:
        model_test = models.create(
            arch_test, pretrained=(not bool(resume_test)), num_classes=class_tgt
        ).to(device)
        model_test = load_model_checkpoint(model_test, resume_test, device)
        model_test.eval()
    else:
        model_test = model

    if args.eval_clean:
        evaluate_all_directions(
            target_set,
            target_name,
            model_test,
            perturbation=None,
            directions=eval_directions,
            args=args,
            device=device,
            tag="Clean",
        )

    noise_h = args.noise_height if args.noise_height is not None else max(1, args.height // 2)
    noise_w = args.noise_width if args.noise_width is not None else max(1, args.width // 2)
    max_eps = args.max_eps / 255.0
    alpha = args.alpha if args.alpha is not None else (max_eps / 12.0)

    if args.load_noise:
        noise = torch.load(args.load_noise, map_location=device).float().to(device)
        noise = torch.clamp(noise, -max_eps, max_eps)
        print(f">> Loaded perturbation from {args.load_noise} with shape {tuple(noise.shape)}")
    else:
        noise = torch.zeros((3, noise_h, noise_w), device=device)

    if not args.eval_only:
        rgb_centroids, ir_centroids = build_centroid_banks(
            model, rgb_centroid_loader, ir_centroid_loader, device
        )

        uadl = UnifiedAdversarialDistortionLoss(
            mu1=args.mu1,
            mu2=args.mu2,
            tau=args.tau,
            lambda_rgb=args.lambda_rgb,
            lambda_ir=args.lambda_ir,
            lambda_mix=args.lambda_mix,
        ).to(device)

        noise.requires_grad_(True)
        delta_rgb = torch.zeros_like(noise, device=device)
        delta_ir = torch.zeros_like(noise, device=device)

        optimizer = MI_SGD(
            [{"params": [noise], "lr": alpha, "momentum": args.momentum, "sign": True}],
            max_eps=max_eps,
        )

        train_start = time.time()
        for epoch in range(args.epoch):
            _, noise, delta_rgb, delta_ir = train_DSUA(
                paired_loader=paired_train_loader,
                net=model,
                noise=noise,
                epoch=epoch,
                optimizer=optimizer,
                rgb_centroids=rgb_centroids,
                ir_centroids=ir_centroids,
                uadl=uadl,
                delta_rgb=delta_rgb,
                delta_ir=delta_ir,
                alpha=alpha,
                max_eps=max_eps,
                args=args,
                device=device,
            )
            if args.eval_each_epoch and (epoch + 1) < args.epoch:
                evaluate_all_directions(
                    target_set,
                    target_name,
                    model_test,
                    perturbation=noise,
                    directions=eval_directions,
                    args=args,
                    device=device,
                    tag=f"Epoch {epoch + 1}",
                )
        print(f">> DSUA optimization finished in {time.time() - train_start:.1f}s")

        if args.save_noise:
            out_dir = osp.dirname(args.save_noise)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            torch.save(noise.detach().cpu(), args.save_noise)
            print(f">> Saved learned universal perturbation to {args.save_noise}")

    evaluate_all_directions(
        target_set,
        target_name,
        model_test,
        perturbation=noise,
        directions=eval_directions,
        args=args,
        device=device,
        tag="DSUA",
    )


if __name__ == "__main__":
    main()
