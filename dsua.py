import os    
import os.path as osp
import argparse
import sys
import torch
from torch.utils.data import DataLoader
from reid import models
from torch.nn import functional as F
from reid import datasets
from utils import get_data, calDist
from reid.utils.data import transforms as T
from torchvision.transforms import Resize, RandomGrayscale
from reid.utils.data.preprocessor import Preprocessor
from reid.evaluators import Evaluator
from torch.optim.optimizer import Optimizer, required
import random
import numpy as np
import math
from reid.evaluators import extract_features
from reid.utils.meters import AverageMeter
import torchvision
import faiss
from torchvision import transforms
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def test(dataset, net, noise, args, evaluator, epoch):

    print(">> Evaluating network on test datasets...")

    net = net.cuda()
    net.eval()
    normalize = T.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    def add_noise(img):
        n = noise.cpu()
        img = img.cpu()
        n = F.interpolate(
            n.unsqueeze(0), mode=MODE, size=tuple(img.shape[-2:]), align_corners=True
        ).squeeze()
        return torch.clamp(img + n, 0, 1)

    query_trans = T.Compose([
        T.RectScale(args.height, args.width),
        T.ToTensor(), T.Lambda(lambda img: add_noise(img)),
        normalize
    ])
    test_transformer = T.Compose([
        T.RectScale(args.height, args.width),
        T.ToTensor(), normalize
    ])
    query_loader = DataLoader(
        Preprocessor(dataset.query, root=dataset.images_dir, transform=query_trans),
        batch_size=args.batch_size, num_workers=0, shuffle=False, pin_memory=True
    )
    gallery_loader = DataLoader(
        Preprocessor(dataset.gallery, root=dataset.images_dir, transform=test_transformer),
        batch_size=args.batch_size, num_workers=8, shuffle=False, pin_memory=True
    )
    qFeats, gFeats, qnames, gnames = [], [], [], []
    with torch.no_grad():
        for (inputs, qname, _, _) in query_loader:
            inputs = inputs.cuda()
            qFeats.append(net(inputs)[0])
            qnames.extend(qname)
        qFeats = torch.cat(qFeats, 0)
        for (inputs, gname, _, _) in gallery_loader:
            inputs = inputs.cuda()
            gFeats.append(net(inputs)[0])
            gnames.extend(gname)
        gFeats = torch.cat(gFeats, 0)
    distMat = calDist(qFeats, gFeats)

    # evaluate on test datasets
    evaluator.evaMat(distMat, dataset.query, dataset.gallery)
    return

def calDist(qFeat, gFeat):
    m, n = qFeat.size(0), gFeat.size(0)
    x = qFeat.view(m, -1)
    y = gFeat.view(n, -1)
    dist_m = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n) + \
             torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_m.addmm_(1, -2, x, y.t())
    return dist_m
CHECK = 1e-5
SAT_MIN = 0.5


class MI_SGD(Optimizer):
    def __init__(
            self, params, lr=required, momentum=0, dampening=0, weight_decay=0,
            nesterov=False, max_eps=10 / 255
    ):
        if lr is not required and lr < 0.0:
            raise ValueError("Error learning rate: {}".format(lr))
        if momentum < 0.0:
            raise ValueError("Error momentum: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Error weight_decay: {}".format(weight_decay))

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            sign=False,
        )
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super(MI_SGD, self).__init__(params, defaults)
        self.sat = 0
        self.sat_prev = 0
        self.max_eps = max_eps

    def __setstate__(self, state):
        super(MI_SGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault("nesterov", False)


    def rescale(self, ):
        for group in self.param_groups:
            if not group["sign"]:
                continue
            for p in group["params"]:
                self.sat_prev = self.sat
                self.sat = (p.data.abs() >= self.max_eps).sum().item() / p.data.numel()
                sat_change = abs(self.sat - self.sat_prev)
                if rescale_check(CHECK, self.sat, sat_change, SAT_MIN):
                    print('rescaled')
                    p.data = p.data / 2

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if group["sign"]:
                    d_p = d_p / (d_p.norm(1) + 1e-12)
                if weight_decay != 0:
                    d_p.add_(weight_decay, p.data)
                if momentum != 0:
                    param_state = self.state[p]
                    if "momentum_buffer" not in param_state:
                        buf = param_state["momentum_buffer"] = torch.zeros_like(p.data)
                        buf.mul_(momentum).add_(d_p)
                    else:
                        buf = param_state["momentum_buffer"]
                        buf.mul_(momentum).add_(1 - dampening, d_p)
                    if nesterov:
                        d_p = d_p.add(momentum, buf)
                    else:
                        d_p = buf

                if group["sign"]:
                    p.data.add_(-group["lr"], d_p.sign())
                    p.data = torch.clamp(p.data, -self.max_eps, self.max_eps)
                else:
                    p.data.add_(-group["lr"], d_p)

        return loss

def rescale_check(check, sat, sat_change, sat_min):
    return sat_change < check and sat > sat_min

def keepGradUpdate(noiseData, optimizer, gradInfo, max_eps):
    weight_decay = optimizer.param_groups[0]["weight_decay"]
    momentum = optimizer.param_groups[0]["momentum"]
    dampening = optimizer.param_groups[0]["dampening"]
    nesterov = optimizer.param_groups[0]["nesterov"]
    lr = optimizer.param_groups[0]["lr"]

    d_p = gradInfo
    if optimizer.param_groups[0]["sign"]:
        d_p = d_p / (d_p.norm(1) + 1e-12)
    if weight_decay != 0:
        d_p.add_(weight_decay, noiseData)
    if momentum != 0:
        param_state = optimizer.state[noiseData]
        if "momentum_buffer" not in param_state:
            buf = param_state["momentum_buffer"] = torch.zeros_like(noiseData.data)
            # buf.mul_(momentum).add_(d_p)
            buf = buf * momentum + d_p
        else:
            buf = param_state["momentum_buffer"]
            buf = buf * momentum + (1 - dampening) * d_p
        if nesterov:
            d_p = d_p + momentum * buf
        else:
            d_p = buf

        if optimizer.param_groups[0]["sign"]:
            noiseData = noiseData - lr * d_p.sign()
            noiseData = torch.clamp(noiseData, -max_eps, max_eps)
        else:
            noiseData = noiseData - lr * d_p.sign()


    return noiseData




def get_features_and_pseudo_labels(net, inputs, centroids, mean, std):
    with torch.no_grad():
        norm_inputs = (inputs - mean) / std
        feat, _ = net(norm_inputs)
        feat_norm = F.normalize(feat.t(), p=2, dim=0)
        scores = centroids.mm(feat_norm)
        _, ranks = torch.sort(scores, dim=0, descending=True)
        pos_idx = ranks[0, :]
        neg_idx = ranks[-1, :]
    pos_features = centroids[pos_idx, :]
    neg_features = centroids[neg_idx, :] 
    return feat, pos_features, neg_features


def process_rgb_branch(net, input_rgb, noise, centroids, optimizer, delta_rgb, beta, mean, std):

    _, pos_feature, _ = get_features_and_pseudo_labels(net, input_rgb, centroids, mean, std)
    current_noise = F.interpolate(noise.unsqueeze(0), mode=MODE, size=tuple(input_rgb.shape[-2:]), align_corners=True).squeeze()
    perturbed_rgb = torch.clamp(input_rgb + current_noise, 0, 1)
    norm_pert_rgb = (perturbed_rgb - mean) / std
    feat_pert_rgb, _ = net(norm_pert_rgb)
    loss_rgb = invert_align_loss(feat_pert_rgb, pos_feature)
    loss_rgb = loss_rgb.view(1)
    grad_rgb = torch.autograd.grad(loss_rgb, noise, retain_graph=True)[0]
    delta_rgb = beta * delta_rgb + (1 - beta) * grad_rgb
    noise_step1 = keepGradUpdate(current_noise, optimizer, delta_rgb, MAX_EPS) 
    return loss_rgb, noise_step1, delta_rgb


def process_ir_branch(net, input_ir, noise_step1, meta_centroids, optimizer, delta_ir, beta, mean, std):

    _, pos_ir_feature, _ = get_features_and_pseudo_labels(net, input_ir, meta_centroids, mean, std)
    new_noise = F.interpolate(noise_step1.unsqueeze(0), mode=MODE, size=tuple(input_ir.shape[-2:]), align_corners=True).squeeze()
    perturbed_ir = torch.clamp(input_ir + new_noise, 0, 1)
    norm_pert_ir = (perturbed_ir - mean) / std
    feat_pert_ir, _ = net(norm_pert_ir)
    optimizer.zero_grad()
    loss_ir = 0.1 * F.triplet_margin_loss(feat_pert_ir, -pos_ir_feature, pos_ir_feature, margin=0.5)
    loss_ir = loss_ir.view(1)
    grad_ir = torch.autograd.grad(loss_ir, new_noise, retain_graph=True)[0]
    delta_ir = beta * delta_ir + (1 - beta) * grad_ir
    noise_step2 = keepGradUpdate(new_noise, optimizer, delta_ir, MAX_EPS)
    return loss_ir, noise_step2, delta_ir


def process_mix_branch(net, mix_input, noise_step2, centroids, meta_centroids, mean, std):
    with torch.no_grad():
        _, rgb_pos, rgb_neg = get_features_and_pseudo_labels(net, mix_input, centroids, mean, std)
        _, ir_pos, ir_neg = get_features_and_pseudo_labels(net, mix_input, meta_centroids, mean, std)
        pos_mix_feature = 0.5 * rgb_pos + 0.5 * ir_pos
        neg_mix_feature = 0.5 * rgb_neg + 0.5 * ir_neg
    final_noise = F.interpolate(noise_step2.unsqueeze(0), mode=MODE, size=tuple(mix_input.shape[-2:]), align_corners=True).squeeze()
    per_mix_input = torch.clamp(mix_input + final_noise, 0, 1)
    norm_per_mix = (per_mix_input - mean) / std
    feat_per_mix, _ = net(norm_per_mix)
    loss_mix = mis_loss(feat_per_mix, pos_mix_feature, neg_mix_feature)
    return loss_mix
def train_DSUA(train_step1_loader, train_step3_loader, net, noise, epoch, optimizer,
                          centroids, metaCentroids, normalize):
  
    global args
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    net.eval() 
    noise.requires_grad = True
    mean = torch.Tensor(normalize.mean).view(1, 3, 1, 1).cuda()
    std = torch.Tensor(normalize.std).view(1, 3, 1, 1).cuda()
    beta = 0.7
    delta_rgb = torch.zeros_like(noise).cuda()
    delta_ir = torch.zeros_like(noise).cuda()  
    end = time.time()
    for i, ((input_rgb, _, _, _), (input_ir, _, _, _)) in enumerate(zip(train_step1_loader, train_step3_loader)):
        data_time.update(time.time() - end)
        input_rgb = input_rgb.cuda()
        input_ir = input_ir.cuda()
        input_rgb, input_ir = modality_swap_and_grayscale(input_rgb, input_ir, swap_ratio=0.1, gray_ratio=0.1)
        half_size = len(input_rgb) // 2
        input_rgb1, input_rgb2 = input_rgb[:half_size], input_rgb[half_size:]
        input_ir1, input_ir2 = input_ir[:half_size], input_ir[half_size:]
        optimizer.zero_grad()
        torch.cuda.empty_cache()
        loss_rgb, noise_step1, delta_rgb = process_rgb_branch(
            net, input_rgb1, noise, centroids, optimizer, delta_rgb, beta, mean, std
        )
        loss_ir, noise_step2, delta_ir = process_ir_branch(
            net, input_ir1, noise_step1, metaCentroids, optimizer, delta_ir, beta, mean, std
        )
        mix_input = input_rgb2 + input_ir2
        loss_mix = process_mix_branch(
            net, mix_input, noise_step2, centroids, metaCentroids, mean, std
        )
        final_loss = loss_rgb + loss_ir + loss_mix
        final_loss.backward()
        optimizer.step()
        losses.update(final_loss.item())

       
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print(
                f"Train: [{epoch + 1}][{i}/{len(train_step1_loader)}]\t"
                f"Batch Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"Data Time {data_time.val:.3f} ({data_time.avg:.3f})\t"
                f"Loss {losses.val:.4f} ({losses.avg:.4f})\t"
                f"Noise l2: {noise.norm():.4f}"
            )          
    noise.requires_grad = False
    return losses.avg, noise
MODE = "bilinear"
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train a Re-ID model with added random grayscale transformation'
    )

    parser.add_argument('--data', type=str, required=True,
                        help='path to reid dataset')
    parser.add_argument('-s', '--source', type=str, default='sysu',
                        choices=datasets.names())
    parser.add_argument('-a', '--arch', type=str, default='resnet50',
                        choices=models.names())
    parser.add_argument('--batch_size', type=int, default=16, required=True,
                        help='number of examples/minibatch')
    parser.add_argument('--num_batches', type=int, required=False,
                        help='number of batches (default entire dataset)')

    parser.add_argument('--resume', type=str, default='', metavar='PATH')
    parser.add_argument('--resume2', type=str, default='', metavar='PATH')
    parser.add_argument('--split', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=5)
    parser.add_argument('--height', type=int, default=256,
                        help="input height, default: 256 for resnet*, "
                             "144 for inception")
    parser.add_argument('--width', type=int, default=128,
                        help="input width, default: 128 for resnet*, "
                             "56 for inception")
    parser.add_argument('--num-instances', type=int, default=8,
                        help="each minibatch consist of "
                             "(batch_size // num_instances) identities, and "
                             "each identity has num_instances instances, "
                             "default: 4")
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument("--max-eps", default=8, type=int, help="max eps")
    parser.add_argument('--combine-trainval', action='store_true',
                        help="train and val sets together for training, "
                             "val set alone for validation")

    args = parser.parse_args()

    sourceSet, sourceSet, num_classes, class_tgt, train_step1, train_step3 = \
        get_data(args.source,
                 args.split, args.data, args.height,
                 args.width, args.batch_size, 8, args.combine_trainval)

    # Add random grayscale transformation to the train transforms
 
    model = models.create(args.arch, pretrained=True, num_classes=num_classes)
    modelTest = models.create(args.arch, pretrained=True, num_classes=class_tgt)
    
    if args.resume:
  
        checkpoint = torch.load(args.resume)
        if 'state_dict' in checkpoint.keys():
            checkpoint = checkpoint['state_dict']
        try:
            model.load_state_dict(checkpoint)
        except:
            allNames = list(checkpoint.keys())
            for name in allNames:
                if name.count('classifier') != 0:
                    del checkpoint[name]
            model.load_state_dict(checkpoint, strict=False)


    if args.resume:  # 确保使用 resume2 参数
    # 加载第二个模型（modelTest）
        checkTgt = torch.load(args.resume)  # 使用 args.resume2
        if 'state_dict' in checkTgt.keys():
            checkTgt = checkTgt['state_dict']
        try:
            modelTest.load_state_dict(checkTgt)
        except:
            allNames = list(checkTgt.keys())
            for name in allNames:
                if name.count('classifier') != 0:
                    del checkTgt[name]
            modelTest.load_state_dict(checkTgt, strict=False)

    model.eval()
    modelTest.eval()
    if torch.cuda.is_available():
        model = model.cuda()
        modelTest = modelTest.cuda()

    features, _ = extract_features(model, train_step1, print_freq=10)
    features = torch.stack([features[f] for f, _, _ in sourceSet.trainval])
    
    metaFeats, _ = extract_features(model, train_step3, print_freq=10)
    metaFeats = torch.stack([metaFeats[f] for f, _, _ in sourceSet.trainval])
    
    if args.source == "sysu_v2":
        ncentroids = 395
    else:
        ncentroids = 206
    if args.source == "llcm_v2":
        ncentroids = 713
        
    fDim = features.shape[1]
    cluster, metaClu = faiss.Kmeans(fDim, ncentroids, niter=20, gpu=True), \
                       faiss.Kmeans(fDim, ncentroids, niter=20, gpu=True)
    cluster.train(features.cpu().numpy())
    metaClu.train(metaFeats.cpu().numpy())
    
    centroids = torch.from_numpy(cluster.centroids).cuda().float()
    metaCentroids = torch.from_numpy(metaClu.centroids).cuda().float()
    
    del metaClu, cluster
    
    evaluator = Evaluator(modelTest, args.print_freq)
    
    evaSrc = Evaluator(model, args.print_freq)
    
    noise = torch.zeros((3, args.height, args.width)).cuda()
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    noise.requires_grad = True
    MAX_EPS = args.max_eps / 255.0
    
    optimizer = MI_SGD(
        [{"params": [noise], "lr": MAX_EPS / 10, "momentum": 1, "sign": True}],
        max_eps=MAX_EPS,
    )
    
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=math.exp(-0.01))
    
    for epoch in range(args.epoch):
        scheduler.step()
        begin_time = time.time()
        loss, noise = train_DSUA(
    train_step1, train_step3, model, noise, epoch, optimizer,
    centroids, metaCentroids, normalize
)
        if epoch % 1 == 0:
            test(sourceSet, modelTest, noise,args, evaluator, epoch)