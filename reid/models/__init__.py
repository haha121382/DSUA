from __future__ import absolute_import
from functools import partial

from .resnet import resnet18, resnet34, resnet50, resnet101, resnet152
from .AGW import embed_net
from .DDAG import embed_net2
from .DEEN import embed_net_deen

__factory = {
    'resnet18': resnet18,
    'resnet34': resnet34,
    'resnet50': resnet50,
    'resnet101': resnet101,
    'resnet152': resnet152,
    'AGW': embed_net,
    'DDAG': embed_net2,
    'DEEN': embed_net_deen,
    'HCLoss': partial(embed_net, no_local='off', gm_pool='off'),
    'MMN': partial(embed_net, no_local='off', gm_pool='on'),
}

_LOWER_MAP = {k.lower(): k for k in __factory}


def names():
    return sorted(__factory.keys())


def create(name, *args, **kwargs):
    key = _LOWER_MAP.get(name.lower(), name)
    if key not in __factory:
        raise KeyError("Unknown model:", name)
    return __factory[key](*args, **kwargs)
