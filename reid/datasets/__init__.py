from __future__ import absolute_import
import warnings
from .regdb import Regdb
from .sysu import Sysu
from .llcm import Llcm

warnings.filterwarnings("ignore")

__factory = {
    'regdb': Regdb,
    'regdb_v2': Regdb,
    'sysu': Sysu,
    'sysu_v2': Sysu,
    'llcm': Llcm,
    'llcm_v2': Llcm,
}


def names():
    return sorted(__factory.keys())


def create(name, root, *args, **kwargs):
    """Create a cross-modality Re-ID dataset instance."""
    key = name.lower()
    if key not in __factory:
        raise KeyError("Unknown dataset:", name)
    return __factory[key](root, *args, **kwargs)


def get_dataset(name, root, *args, **kwargs):
    warnings.warn("get_dataset is deprecated. Use create instead.")
    return create(name, root, *args, **kwargs)
