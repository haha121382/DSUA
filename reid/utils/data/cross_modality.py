import os.path as osp
from collections import defaultdict
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset as TorchDataset, Sampler


def detect_rgb_ir_cameras(samples, images_dir):
    """Identify which camera IDs correspond to RGB (visible) vs IR (infrared/thermal).

    Uses standard camera conventions first and verifies against pixel channel chromaticity
    (|R - G| + |G - B|) on sample images when available.
    """
    cam_to_files = defaultdict(list)
    for fname, _, camid in samples:
        if len(cam_to_files[camid]) < 5:
            cam_to_files[camid].append(fname)

    cams = sorted(cam_to_files.keys())
    if len(cams) <= 1:
        return set(cams), set(cams)

    # Measure mean chromaticity per camera if image files exist
    cam_chroma = {}
    for camid in cams:
        diffs = []
        for fname in cam_to_files[camid]:
            fpath = fname if osp.isabs(fname) or images_dir is None else osp.join(images_dir, fname)
            if osp.isfile(fpath):
                try:
                    arr = np.asarray(Image.open(fpath).convert('RGB'), dtype=np.float32)
                    diff = np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2]))
                    diffs.append(diff)
                except Exception:
                    pass
        if diffs:
            cam_chroma[camid] = float(np.mean(diffs))

    if len(cam_chroma) == len(cams):
        rgb_cams = {c for c, val in cam_chroma.items() if val > 1.0}
        ir_cams = {c for c, val in cam_chroma.items() if val <= 1.0}
        if rgb_cams and ir_cams:
            return rgb_cams, ir_cams

    # Fallback to standard camera ID conventions
    if set(cams).issubset({0, 1, 2, 3, 4, 5}) and len(cams) >= 4:
        # 0-indexed SYSU-MM01: cams 0,1,3,4 are RGB; cams 2,5 are IR
        rgb_cams = {c for c in cams if c in {0, 1, 3, 4}}
        ir_cams = {c for c in cams if c in {2, 5}}
        if rgb_cams and ir_cams:
            return rgb_cams, ir_cams
    if set(cams).issubset({1, 2, 3, 4, 5, 6}) and len(cams) >= 4:
        # 1-indexed SYSU-MM01: cams 1,2,4,5 are RGB; cams 3,6 are IR
        rgb_cams = {c for c in cams if c in {1, 2, 4, 5}}
        ir_cams = {c for c in cams if c in {3, 6}}
        if rgb_cams and ir_cams:
            return rgb_cams, ir_cams

    # 2-camera or 3-camera preprocessed split: first camera is RGB, remaining are IR
    rgb_cams = {cams[0]}
    ir_cams = set(cams[1:])
    return rgb_cams, ir_cams


class PairedCrossModalityDataset(TorchDataset):
    """Dataset yielding identity-matched (visible, infrared) pairs for DSUA training.

    Matches Section 3.3 and Algorithm 1 (line 5):
    Each item k in a mini-batch returns (img_rgb, img_ir, pid) from the same identity.
    """

    def __init__(self, rgb_samples, ir_samples, root=None, transform=None):
        super().__init__()
        self.root = root
        self.transform = transform

        self.rgb_by_pid = defaultdict(list)
        self.ir_by_pid = defaultdict(list)
        for fname, pid, camid in rgb_samples:
            self.rgb_by_pid[int(pid)].append((fname, int(pid), int(camid)))
        for fname, pid, camid in ir_samples:
            self.ir_by_pid[int(pid)].append((fname, int(pid), int(camid)))

        common_pids = sorted(set(self.rgb_by_pid.keys()) & set(self.ir_by_pid.keys()))
        if not common_pids:
            # Fallback if disjoint pids exist in a synthetic split
            all_pids = sorted(set(self.rgb_by_pid.keys()) | set(self.ir_by_pid.keys()))
            for pid in all_pids:
                if not self.rgb_by_pid[pid]:
                    self.rgb_by_pid[pid] = list(ir_samples[:1])
                if not self.ir_by_pid[pid]:
                    self.ir_by_pid[pid] = list(rgb_samples[:1])
            common_pids = all_pids

        self.pids = common_pids
        # Build epoch index list proportional to dataset size
        self.pairs = []
        for pid in self.pids:
            rgb_list = self.rgb_by_pid[pid]
            ir_list = self.ir_by_pid[pid]
            count = max(len(rgb_list), len(ir_list))
            for idx in range(count):
                r_item = rgb_list[idx % len(rgb_list)]
                i_item = ir_list[idx % len(ir_list)]
                self.pairs.append((r_item[0], i_item[0], pid))

    def _load_image(self, fname):
        fpath = fname if (self.root is None or osp.isabs(fname)) else osp.join(self.root, fname)
        img = Image.open(fpath).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.pairs)

    def sample_pair_for_pid(self, pid):
        r_fname, _, _ = random.choice(self.rgb_by_pid[pid])
        i_fname, _, _ = random.choice(self.ir_by_pid[pid])
        return self._load_image(r_fname), self._load_image(i_fname), pid

    def __getitem__(self, index):
        if isinstance(index, tuple) and len(index) == 2 and index[0] == 'pid':
            return self.sample_pair_for_pid(index[1])
        _, _, pid = self.pairs[index]
        # Randomly pair an RGB and IR instance of the same identity at each step
        return self.sample_pair_for_pid(pid)


class PairedIdentitySampler(Sampler):
    """PK-style sampler yielding identity-matched cross-modality pairs.

    Each mini-batch of size B consists of (B // num_instances) identities with
    num_instances visible-infrared pairs per identity.
    """

    def __init__(self, paired_dataset: PairedCrossModalityDataset, batch_size: int = 32, num_instances: int = 4):
        self.dataset = paired_dataset
        self.pids = list(paired_dataset.pids)
        self.batch_size = batch_size
        self.num_instances = max(1, min(num_instances, batch_size))
        self.pids_per_batch = max(1, self.batch_size // self.num_instances)

        # Match total iterations per epoch to dataset length
        total_pairs = max(len(self.dataset), self.batch_size)
        self.num_batches = max(1, total_pairs // self.batch_size)

    def __len__(self):
        return self.num_batches * self.batch_size

    def __iter__(self):
        indices = []
        pool = []
        for _ in range(self.num_batches):
            batch_pids = []
            while len(batch_pids) < self.pids_per_batch:
                if not pool:
                    pool = list(self.pids)
                    random.shuffle(pool)
                batch_pids.append(pool.pop())
            for pid in batch_pids:
                for _ in range(self.num_instances):
                    indices.append(('pid', pid))
            # Pad if batch_size is not divisible by num_instances
            while len(indices) % self.batch_size != 0:
                indices.append(('pid', random.choice(batch_pids)))
        return iter(indices)
