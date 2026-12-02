from __future__ import print_function, absolute_import
import time
from collections import OrderedDict, namedtuple
import numpy as np
import torch
from .evaluation_metrics import cmc, mean_ap
from .feature_extraction import extract_cnn_feature
from .utils.meters import AverageMeter


def extract_features(model, data_loader, print_freq=10, metric=None, modal=1):
    model.eval()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    features = OrderedDict()
    labels = OrderedDict()
    end = time.time()
    for i, (imgs, fnames, pids, _) in enumerate(data_loader):
        data_time.update(time.time() - end)

        outputs = extract_cnn_feature(model, imgs, modal=modal)
        for fname, output, pid in zip(fnames, outputs, pids):
            features[fname] = output
            labels[fname] = int(pid)
        batch_time.update(time.time() - end)
        end = time.time()
        if print_freq > 0 and (i + 1) % print_freq == 0:
            print(
                'Extract Features: [{}/{}]\t'
                'Batch Time {:.3f} ({:.3f})\t'
                'Data Time {:.3f} ({:.3f})'.format(
                    i + 1,
                    len(data_loader),
                    batch_time.val,
                    batch_time.avg,
                    data_time.val,
                    data_time.avg,
                )
            )
    return features, labels


def pairwise_distance(features, query=None, gallery=None, metric=None):
    if query is None and gallery is None:
        n = len(features)
        x = torch.cat(list(features.values()))
        x = x.view(n, -1)
        if metric is not None:
            x = metric.transform(x)
        dist = torch.pow(x, 2).sum(dim=1, keepdim=True) * 2
        dist = dist.expand(n, n) - 2 * torch.mm(x, x.t())
        return dist

    x = torch.cat([features[f].unsqueeze(0) for f, _, _ in query], 0)
    y = torch.cat([features[f].unsqueeze(0) for f, _, _ in gallery], 0)
    m, n = x.size(0), y.size(0)
    x = x.view(m, -1)
    y = y.view(n, -1)
    if metric is not None:
        x = metric.transform(x)
        y = metric.transform(y)
    dist = (
        torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n)
        + torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    )
    dist.addmm_(x, y.t(), beta=1.0, alpha=-2.0)
    return dist


def evaluate_cross_modality(
    distmat,
    query_ids,
    gallery_ids,
    query_cams=None,
    gallery_cams=None,
    dataset_name='sysu',
    mode='all',
    max_rank=20,
):
    """Standard cross-modality ReID CMC & mAP evaluation for SYSU-MM01, RegDB, and LLCM."""
    if isinstance(distmat, torch.Tensor):
        distmat = distmat.detach().cpu().numpy()
    q_pids = np.asarray(query_ids)
    g_pids = np.asarray(gallery_ids)
    q_camids = np.asarray(query_cams) if query_cams is not None else np.zeros_like(q_pids)
    g_camids = np.asarray(gallery_cams) if gallery_cams is not None else np.ones_like(g_pids)

    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_ap = []
    num_valid_q = 0.0

    is_sysu = 'sysu' in dataset_name.lower()

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        if is_sysu:
            # Standard SYSU-MM01 room exclusion: cam 2 (0-idx: 1 or 1-idx: 2) and cam 3 (0-idx: 2 or 1-idx: 3)
            # When using 1-indexed cameras {1..6}, IR cam3 vs RGB cam2 in same indoor scene are excluded.
            remove = ((q_camid == 3) & (g_camids[order] == 2)) | (
                (q_camid == 2) & (g_camids[order] == 3)
            )
        else:
            remove = np.zeros(num_g, dtype=bool)

        keep = np.invert(remove)
        raw_cmc = matches[q_idx][keep]
        if not np.any(raw_cmc):
            continue

        cmc_vec = raw_cmc.cumsum()
        cmc_vec[cmc_vec > 1] = 1
        all_cmc.append(cmc_vec[:max_rank])

        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        tmp_cmc = [x / (i + 1.0) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * raw_cmc
        ap = tmp_cmc.sum() / num_rel
        all_ap.append(ap)
        num_valid_q += 1.0

    if num_valid_q == 0:
        raise RuntimeError("Error: all query identities do not appear in gallery.")

    all_cmc = np.asarray(all_cmc).astype(np.float32).sum(0) / num_valid_q
    mAP = float(np.mean(all_ap))
    return all_cmc, mAP


def evaluate_all(
    distmat,
    query=None,
    gallery=None,
    query_ids=None,
    gallery_ids=None,
    query_cams=None,
    gallery_cams=None,
    cmc_topk=(1, 10, 20),
    verbose=True,
):
    if query is not None and gallery is not None:
        query_ids = [item[1] for item in query]
        gallery_ids = [item[1] for item in gallery]
        query_cams = [item[2] for item in query]
        gallery_cams = [item[2] for item in gallery]
    else:
        assert (
            query_ids is not None
            and gallery_ids is not None
            and query_cams is not None
            and gallery_cams is not None
        )
    mAP = mean_ap(distmat, query_ids, gallery_ids, query_cams, gallery_cams)
    cmc_configs = {
        'score': dict(
            separate_camera_set=False,
            single_gallery_shot=False,
            first_match_break=True,
        )
    }
    cmc_scores = {
        name: cmc(distmat, query_ids, gallery_ids, query_cams, gallery_cams, **params)
        for name, params in cmc_configs.items()
    }
    rank_score = namedtuple('rank_score', ['map', 'score'])
    if verbose:
        print('Mean AP: {:4.2%}'.format(mAP))
        print('CMC Scores{:>12}'.format('score'))
        for k in cmc_topk:
            if k - 1 < len(cmc_scores['score']):
                print('  top-{:<4}{:12.2%}'.format(k, cmc_scores['score'][k - 1]))
    return rank_score(mAP, cmc_scores['score'])


class Evaluator(object):
    def __init__(self, model, print_freq=10):
        super(Evaluator, self).__init__()
        self.model = model
        self.print_freq = print_freq

    def evaluate(self, data_loader, query, gallery, metric=None):
        features, _ = extract_features(self.model, data_loader, print_freq=self.print_freq)
        distmat = pairwise_distance(features, query, gallery, metric=metric)
        return evaluate_all(distmat, query=query, gallery=gallery)

    def evaMat(self, distMat, query, gallery, saveRank=False, root=None, verbose=True):
        return evaluate_all(distMat, query=query, gallery=gallery, verbose=verbose)
