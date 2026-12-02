from __future__ import print_function, absolute_import
from collections import defaultdict
import os.path as osp
import re
import numpy as np
from ..utils.data import Dataset
from ..utils.data.cross_modality import detect_rgb_ir_cameras
from ..utils.serialization import read_json


def _pluck(identities, indices, relabel=False):
    ret = []
    for index, pid in enumerate(indices):
        pid_images = identities[pid]
        for camid, cam_images in enumerate(pid_images):
            for fname in cam_images:
                name = osp.splitext(fname)[0]
                x, y, _ = map(int, name.split('_'))
                assert pid == x and camid == y
                ret.append((fname, index if relabel else pid, camid))
    return ret


class Llcm(Dataset):
    """LLCM Low-Light Cross-Modality Person Re-ID Dataset (Zhang & Wang, CVPR 2023).

    Supports both:
    1. Native LLCM layout (vis/, nir/, test_vis/, test_nir/, idx/{train,test}_{vis,nir}.txt).
    2. Preprocessed open-reid layout (images/ + meta.json + splits.json).
    """

    _CAM_PATTERN = re.compile(r'_c(\d+)')

    def __init__(self, root, split_id=0, num_val=0.1, download=False):
        super(Llcm, self).__init__(root, split_id=split_id)
        self.is_native = self._check_native()
        self.train_rgb = []
        self.train_ir = []
        self.test_rgb = []
        self.test_ir = []

        if self.is_native:
            self._load_native()
        else:
            if not self._check_integrity():
                raise RuntimeError(
                    f"LLCM dataset not found at {self.root}. "
                    "Provide either native LLCM (idx/train_vis.txt, ...) or preprocessed meta.json/splits.json."
                )
            self.load(num_val)

    def _check_native(self):
        return osp.isdir(osp.join(self.root, 'idx')) and osp.isfile(
            osp.join(self.root, 'idx', 'train_vis.txt')
        )

    @property
    def images_dir(self):
        if self.is_native:
            return self.root
        return osp.join(self.root, 'images')

    def _parse_llcm_idx(self, fpath, default_cam_offset=0, relabel=False):
        raw_items = []
        pids = set()
        with open(fpath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    rel_path, pid = parts[0], int(parts[1])
                    m = self._CAM_PATTERN.search(osp.basename(rel_path))
                    camid = int(m.group(1)) + default_cam_offset if m else default_cam_offset
                    raw_items.append((rel_path, pid, camid))
                    pids.add(pid)
        pid2label = {p: idx for idx, p in enumerate(sorted(pids))}
        return [
            (rel_path, pid2label[pid] if relabel else pid, camid)
            for rel_path, pid, camid in raw_items
        ], len(pids)

    def _load_native(self, verbose=True):
        idx_dir = osp.join(self.root, 'idx')
        self.train_rgb, n_train = self._parse_llcm_idx(
            osp.join(idx_dir, 'train_vis.txt'), default_cam_offset=0, relabel=True
        )
        self.train_ir, _ = self._parse_llcm_idx(
            osp.join(idx_dir, 'train_nir.txt'), default_cam_offset=100, relabel=True
        )
        self.test_rgb, n_test = self._parse_llcm_idx(
            osp.join(idx_dir, 'test_vis.txt'), default_cam_offset=0, relabel=False
        )
        self.test_ir, _ = self._parse_llcm_idx(
            osp.join(idx_dir, 'test_nir.txt'), default_cam_offset=100, relabel=False
        )

        self.trainval = self.train_rgb + self.train_ir
        self.train = self.trainval
        self.val = []
        self.num_train_ids = n_train
        self.num_val_ids = 0
        self.num_trainval_ids = n_train

        self.query = self.test_rgb
        self.gallery = self.test_ir

        if verbose:
            print(self.__class__.__name__, "(native LLCM) dataset loaded")
            print("  Subset    | # ids | # images")
            print("  ----------------------------")
            print(f"  Train RGB | {n_train:5d} | {len(self.train_rgb):8d}")
            print(f"  Train IR  | {n_train:5d} | {len(self.train_ir):8d}")
            print(f"  Test RGB  | {n_test:5d} | {len(self.test_rgb):8d}")
            print(f"  Test IR   | {n_test:5d} | {len(self.test_ir):8d}")

    @staticmethod
    def _sample_single_shot_gallery(pool_samples, seed=0):
        rng = np.random.RandomState(seed)
        by_cam_pid = defaultdict(list)
        for item in pool_samples:
            by_cam_pid[(item[2], item[1])].append(item)
        sampled = []
        for key in sorted(by_cam_pid.keys()):
            candidates = by_cam_pid[key]
            sampled.append(candidates[rng.randint(len(candidates))])
        return sampled

    def get_eval_split(self, direction='vis2ir', mode=None, trial=0, single_shot_gallery=True):
        if self.is_native:
            if direction == 'vis2ir':
                g_pool = self._sample_single_shot_gallery(self.test_ir, seed=trial) if single_shot_gallery else self.test_ir
                return self.test_rgb, g_pool, 1, 2
            elif direction == 'ir2vis':
                g_pool = self._sample_single_shot_gallery(self.test_rgb, seed=trial) if single_shot_gallery else self.test_rgb
                return self.test_ir, g_pool, 2, 1
            raise ValueError(f"Unknown direction: {direction}")

        q_rgb_cams, _ = detect_rgb_ir_cameras(self.query + self.gallery, self.images_dir)
        q_is_rgb = sum(1 for _, _, c in self.query if c in q_rgb_cams) >= len(self.query) / 2.0
        vis_set = self.query if q_is_rgb else self.gallery
        ir_set = self.gallery if q_is_rgb else self.query
        if direction == 'vis2ir':
            return vis_set, ir_set, 1, 2
        elif direction == 'ir2vis':
            return ir_set, vis_set, 2, 1
        raise ValueError(f"Unknown direction: {direction}")

    def load(self, num_val=0.1, verbose=True):
        splits = read_json(osp.join(self.root, 'splits.json'))
        if self.split_id >= len(splits):
            raise ValueError(f"split_id exceeds total splits {len(splits)}")
        self.split = splits[self.split_id]

        trainval_pids = np.asarray(self.split['trainval'])
        num = len(trainval_pids)
        if isinstance(num_val, float):
            num_val = int(round(num * num_val))
        if num_val > 0 and num_val < num:
            shuffled = trainval_pids.copy()
            np.random.shuffle(shuffled)
            train_pids = sorted(shuffled[:-num_val])
            val_pids = sorted(shuffled[-num_val:])
        else:
            train_pids = sorted(trainval_pids)
            val_pids = []

        self.meta = read_json(osp.join(self.root, 'meta.json'))
        identities = self.meta['identities']

        self.train = _pluck(identities, train_pids, relabel=True)
        self.val = _pluck(identities, val_pids, relabel=True) if val_pids else []
        self.trainval = _pluck(identities, sorted(trainval_pids), relabel=True)
        self.num_train_ids = len(train_pids)
        self.num_val_ids = len(val_pids)
        self.num_trainval_ids = len(trainval_pids)

        rgb_cams, ir_cams = detect_rgb_ir_cameras(self.trainval, self.images_dir)
        self.train_rgb = [x for x in self.trainval if x[2] in rgb_cams]
        self.train_ir = [x for x in self.trainval if x[2] in ir_cams]

        self.query = []
        for fname in self.meta['query_fnames']:
            pid, cam, _ = map(int, osp.splitext(fname)[0].split('_'))
            self.query.append((fname, pid, cam))
        self.gallery = []
        for fname in self.meta['gallery_fnames']:
            pid, cam, _ = map(int, osp.splitext(fname)[0].split('_'))
            self.gallery.append((fname, pid, cam))

        if verbose:
            print(self.__class__.__name__, "dataset loaded")
            print("  Subset    | # ids | # images")
            print("  ----------------------------")
            print(f"  Trainval  | {self.num_trainval_ids:5d} | {len(self.trainval):8d}")
            print(f"  Train RGB | {self.num_trainval_ids:5d} | {len(self.train_rgb):8d}")
            print(f"  Train IR  | {self.num_trainval_ids:5d} | {len(self.train_ir):8d}")
            print(f"  Query     | {len(self.split['query']):5d} | {len(self.query):8d}")
            print(f"  Gallery   | {len(self.split['gallery']):5d} | {len(self.gallery):8d}")
