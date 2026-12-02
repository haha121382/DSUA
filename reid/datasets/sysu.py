from __future__ import print_function, absolute_import
import os
import os.path as osp
from collections import defaultdict
import numpy as np
from ..utils.data import Dataset
from ..utils.data.cross_modality import detect_rgb_ir_cameras
from ..utils.osutils import mkdir_if_missing
from ..utils.serialization import read_json, write_json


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


class Sysu(Dataset):
    """SYSU-MM01 Cross-Modality Person Re-ID Dataset.

    Supports both:
    1. Native SYSU-MM01 layout (cam1..cam6 + exp/{train_id,val_id,test_id}.txt), with
       all-search and indoor-search protocols and 10-trial randomized gallery sampling.
    2. Preprocessed open-reid layout (images/ + meta.json + splits.json).
    """

    url = 'https://github.com/wuancong/SYSU-MM01'

    def __init__(self, root, split_id=0, num_val=96, download=False):
        super(Sysu, self).__init__(root, split_id=split_id)
        self.is_native = self._check_native()
        self.train_rgb = []
        self.train_ir = []
        self.test_rgb_all = []
        self.test_rgb_indoor = []
        self.test_ir = []

        if self.is_native:
            self._load_native()
        else:
            if download:
                self.download()
            if not self._check_integrity():
                raise RuntimeError(
                    f"SYSU-MM01 dataset not found at {self.root}. "
                    "Provide either native SYSU-MM01 (cam1..cam6, exp/) or preprocessed meta.json/splits.json."
                )
            self.load(num_val)

    def _check_native(self):
        return osp.isdir(osp.join(self.root, 'exp')) and osp.isdir(osp.join(self.root, 'cam1'))

    @property
    def images_dir(self):
        if self.is_native:
            return self.root
        return osp.join(self.root, 'images')

    @staticmethod
    def _read_id_file(fpath):
        with open(fpath, 'r') as f:
            line = f.read().strip()
        return [int(x) for x in line.split(',') if x.strip()]

    def _collect_cam_images(self, pids, cams, relabel=False):
        pid2label = {pid: idx for idx, pid in enumerate(sorted(pids))}
        samples = []
        for cam in cams:
            cam_Name = f'cam{cam}'
            for pid in sorted(pids):
                pid_dir = osp.join(self.root, cam_Name, f'{pid:04d}')
                if not osp.isdir(pid_dir):
                    continue
                for fname in sorted(os.listdir(pid_dir)):
                    if fname.lower().endswith(('.jpg', '.png', '.bmp', '.jpeg')):
                        rel_path = osp.join(cam_Name, f'{pid:04d}', fname)
                        label = pid2label[pid] if relabel else pid
                        samples.append((rel_path, label, cam))
        return samples

    def _load_native(self, verbose=True):
        train_ids = self._read_id_file(osp.join(self.root, 'exp', 'train_id.txt'))
        val_ids = self._read_id_file(osp.join(self.root, 'exp', 'val_id.txt'))
        test_ids = self._read_id_file(osp.join(self.root, 'exp', 'test_id.txt'))
        trainval_ids = sorted(set(train_ids) | set(val_ids))

        rgb_cams_all = [1, 2, 4, 5]
        rgb_cams_indoor = [1, 2]
        ir_cams = [3, 6]

        self.train_rgb = self._collect_cam_images(trainval_ids, rgb_cams_all, relabel=True)
        self.train_ir = self._collect_cam_images(trainval_ids, ir_cams, relabel=True)
        self.trainval = self.train_rgb + self.train_ir
        self.train = self._collect_cam_images(train_ids, rgb_cams_all + ir_cams, relabel=True)
        self.val = self._collect_cam_images(val_ids, rgb_cams_all + ir_cams, relabel=True)

        self.num_train_ids = len(train_ids)
        self.num_val_ids = len(val_ids)
        self.num_trainval_ids = len(trainval_ids)

        self.test_rgb_all = self._collect_cam_images(test_ids, rgb_cams_all, relabel=False)
        self.test_rgb_indoor = self._collect_cam_images(test_ids, rgb_cams_indoor, relabel=False)
        self.test_ir = self._collect_cam_images(test_ids, ir_cams, relabel=False)

        # Default visible->infrared query/gallery
        self.query = self.test_rgb_all
        self.gallery = self.test_ir

        if verbose:
            print(self.__class__.__name__, "(native SYSU-MM01) dataset loaded")
            print("  Subset     | # ids | # images")
            print("  -----------------------------")
            print(f"  Train RGB  | {self.num_trainval_ids:5d} | {len(self.train_rgb):8d}")
            print(f"  Train IR   | {self.num_trainval_ids:5d} | {len(self.train_ir):8d}")
            print(f"  Test RGB   | {len(test_ids):5d} | {len(self.test_rgb_all):8d}")
            print(f"  Test IR    | {len(test_ids):5d} | {len(self.test_ir):8d}")

    @staticmethod
    def _sample_single_shot_gallery(pool_samples, seed=0):
        rng = np.random.RandomState(seed)
        by_cam_pid = defaultdict(list)
        for item in pool_samples:
            by_cam_pid[(item[2], item[1])].append(item)
        sampled = []
        for key in sorted(by_cam_pid.keys()):
            candidates = by_cam_pid[key]
            choice = candidates[rng.randint(len(candidates))]
            sampled.append(choice)
        return sampled

    def get_eval_split(self, direction='vis2ir', mode=None, trial=0, single_shot_gallery=True):
        """Return (query, gallery, query_modal, gallery_modal) for the specified protocol.

        Following Section 4.1:
        - Visible -> Infrared uses all-search by default.
        - Infrared -> Visible uses indoor-search by default.
        """
        if self.is_native:
            if direction == 'vis2ir':
                eff_mode = mode if mode is not None else 'all'
                q_pool = self.test_rgb_indoor if eff_mode == 'indoor' else self.test_rgb_all
                g_pool = self._sample_single_shot_gallery(self.test_ir, seed=trial) if single_shot_gallery else self.test_ir
                return q_pool, g_pool, 1, 2
            elif direction == 'ir2vis':
                eff_mode = mode if mode is not None else 'indoor'
                rgb_pool = self.test_rgb_indoor if eff_mode == 'indoor' else self.test_rgb_all
                q_pool = self.test_ir
                g_pool = self._sample_single_shot_gallery(rgb_pool, seed=trial) if single_shot_gallery else rgb_pool
                return q_pool, g_pool, 2, 1
            else:
                raise ValueError(f"Unknown direction: {direction}")

        # Preprocessed meta.json layout
        q_rgb_cams, _ = detect_rgb_ir_cameras(self.query + self.gallery, self.images_dir)
        q_is_rgb = sum(1 for _, _, c in self.query if c in q_rgb_cams) >= len(self.query) / 2.0
        vis_set = self.query if q_is_rgb else self.gallery
        ir_set = self.gallery if q_is_rgb else self.query
        if direction == 'vis2ir':
            return vis_set, ir_set, 1, 2
        elif direction == 'ir2vis':
            return ir_set, vis_set, 2, 1
        raise ValueError(f"Unknown direction: {direction}")

    def download(self):
        if self._check_integrity():
            return
        import re
        import shutil
        from glob import glob
        from zipfile import ZipFile

        raw_dir = osp.join(self.root, 'raw')
        mkdir_if_missing(raw_dir)
        fpath = osp.join(raw_dir, 'sysu_v2.zip')
        if not osp.isfile(fpath):
            raise RuntimeError(f"Please place dataset archive at {fpath}")
        with ZipFile(fpath) as z:
            z.extractall(path=raw_dir)

        images_dir = osp.join(self.root, 'images')
        mkdir_if_missing(images_dir)
        identities = [[[] for _ in range(6)] for _ in range(534)]

        def register(subdir, pattern=re.compile(r'([-\d]+)_c(\d)')):
            fnames = []
            fpaths = sorted(glob(osp.join(raw_dir, subdir, '*.jpg')))
            pids = set()
            for fp in fpaths:
                fn = osp.basename(fp)
                pid, cam = map(int, pattern.search(fn).groups())
                if pid == -1:
                    continue
                cam -= 1
                pids.add(pid)
                out_fn = '{:08d}_{:02d}_{:04d}.jpg'.format(pid, cam, len(identities[pid][cam]))
                identities[pid][cam].append(out_fn)
                shutil.copy(fp, osp.join(images_dir, out_fn))
                fnames.append(out_fn)
            return pids, fnames

        trainval_pids, _ = register('bounding_box_train')
        gallery_pids, gallery_fnames = register('bounding_box_test')
        query_pids, query_fnames = register('query')

        meta = {
            'name': 'SYSU',
            'shot': 'multiple',
            'num_cameras': 6,
            'identities': identities,
            'query_fnames': query_fnames,
            'gallery_fnames': gallery_fnames,
        }
        write_json(meta, osp.join(self.root, 'meta.json'))
        splits = [{
            'trainval': sorted(list(trainval_pids)),
            'query': sorted(list(query_pids)),
            'gallery': sorted(list(gallery_pids)),
        }]
        write_json(splits, osp.join(self.root, 'splits.json'))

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
