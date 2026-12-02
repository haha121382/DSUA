from __future__ import print_function, absolute_import
import os.path as osp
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


class Regdb(Dataset):
    """RegDB Visible-Thermal Person Re-ID Dataset.

    Supports both:
    1. Native RegDB layout (Visible/, Thermal/, idx/{train,test}_{visible,thermal}_{trial}.txt).
    2. Preprocessed open-reid layout (images/ + meta.json + splits.json).
    """

    def __init__(self, root, split_id=0, num_val=30, download=False, trial=None):
        super(Regdb, self).__init__(root, split_id=split_id)
        self.trial = trial if trial is not None else (split_id + 1)
        self.is_native = self._check_native()
        self.train_rgb = []
        self.train_ir = []
        self.test_rgb = []
        self.test_ir = []

        if self.is_native:
            self._load_native(self.trial)
        else:
            if download:
                self.download()
            if not self._check_integrity():
                raise RuntimeError(
                    f"RegDB dataset not found at {self.root}. "
                    "Provide either native RegDB (Visible/, Thermal/, idx/) or preprocessed meta.json/splits.json."
                )
            self.load(num_val)

    def _check_native(self):
        return osp.isdir(osp.join(self.root, 'idx')) and (
            osp.isdir(osp.join(self.root, 'Visible')) or osp.isdir(osp.join(self.root, 'Thermal'))
        )

    @property
    def images_dir(self):
        if self.is_native:
            return self.root
        return osp.join(self.root, 'images')

    @staticmethod
    def _parse_idx_file(fpath, camid, relabel=False):
        raw_items = []
        pids = set()
        with open(fpath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    rel_path, pid = parts[0], int(parts[1])
                    raw_items.append((rel_path, pid))
                    pids.add(pid)
        pid2label = {p: idx for idx, p in enumerate(sorted(pids))}
        return [
            (rel_path, pid2label[pid] if relabel else pid, camid)
            for rel_path, pid in raw_items
        ], len(pids)

    def _load_native(self, trial=1, verbose=True):
        trial = max(1, min(10, int(trial)))
        idx_dir = osp.join(self.root, 'idx')
        self.train_rgb, n_train_rgb = self._parse_idx_file(
            osp.join(idx_dir, f'train_visible_{trial}.txt'), camid=0, relabel=True
        )
        self.train_ir, _ = self._parse_idx_file(
            osp.join(idx_dir, f'train_thermal_{trial}.txt'), camid=1, relabel=True
        )
        self.test_rgb, n_test_rgb = self._parse_idx_file(
            osp.join(idx_dir, f'test_visible_{trial}.txt'), camid=0, relabel=False
        )
        self.test_ir, _ = self._parse_idx_file(
            osp.join(idx_dir, f'test_thermal_{trial}.txt'), camid=1, relabel=False
        )

        self.trainval = self.train_rgb + self.train_ir
        self.train = self.trainval
        self.val = []
        self.num_train_ids = n_train_rgb
        self.num_val_ids = 0
        self.num_trainval_ids = n_train_rgb

        self.query = self.test_rgb
        self.gallery = self.test_ir

        if verbose:
            print(f"{self.__class__.__name__} (native RegDB, trial={trial}) dataset loaded")
            print("  Subset    | # ids | # images")
            print("  ----------------------------")
            print(f"  Train RGB | {n_train_rgb:5d} | {len(self.train_rgb):8d}")
            print(f"  Train IR  | {n_train_rgb:5d} | {len(self.train_ir):8d}")
            print(f"  Test RGB  | {n_test_rgb:5d} | {len(self.test_rgb):8d}")
            print(f"  Test IR   | {n_test_rgb:5d} | {len(self.test_ir):8d}")

    def get_eval_split(self, direction='vis2ir', mode=None, trial=0, single_shot_gallery=False):
        if self.is_native:
            if direction == 'vis2ir':
                return self.test_rgb, self.test_ir, 1, 2
            elif direction == 'ir2vis':
                return self.test_ir, self.test_rgb, 2, 1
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

    def download(self):
        if self._check_integrity():
            return
        import re
        import shutil
        from glob import glob
        from zipfile import ZipFile

        raw_dir = osp.join(self.root, 'raw')
        mkdir_if_missing(raw_dir)
        fpath = osp.join(raw_dir, 'regdb_v2.zip')
        if not osp.isfile(fpath):
            raise RuntimeError(f"Please place dataset archive at {fpath}")
        with ZipFile(fpath) as z:
            z.extractall(path=raw_dir)

        images_dir = osp.join(self.root, 'images')
        mkdir_if_missing(images_dir)
        identities = [[[] for _ in range(3)] for _ in range(413)]

        def register(subdir, pattern=re.compile(r'([-\d]+)_c(\d)')):
            fnames = []
            fpaths = sorted(glob(osp.join(raw_dir, subdir, '*.bmp')))
            pids = set()
            for fp in fpaths:
                fn = osp.basename(fp)
                pid, cam = map(int, pattern.search(fn).groups())
                if pid == -1:
                    continue
                cam -= 1
                pids.add(pid)
                out_fn = '{:08d}_{:02d}_{:04d}.bmp'.format(pid, cam, len(identities[pid][cam]))
                identities[pid][cam].append(out_fn)
                shutil.copy(fp, osp.join(images_dir, out_fn))
                fnames.append(out_fn)
            return pids, fnames

        trainval_pids, _ = register('bounding_box_train')
        gallery_pids, gallery_fnames = register('bounding_box_test')
        query_pids, query_fnames = register('query')

        meta = {
            'name': 'Regdb',
            'shot': 'multiple',
            'num_cameras': 3,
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
