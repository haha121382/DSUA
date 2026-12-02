from __future__ import absolute_import
from collections import OrderedDict

import torch
import warnings
from ..utils import to_torch

warnings.filterwarnings("ignore")


def extract_cnn_feature(model, inputs, modules=None, modal=1):
    model.eval()
    inputs = to_torch(inputs)
    if torch.cuda.is_available():
        inputs = inputs.cuda(non_blocking=True)
    with torch.no_grad():
        if modules is None:
            try:
                outputs = model(inputs, modal=modal)[0]
            except TypeError:
                outputs = model(inputs)[0]
            return outputs.detach().cpu()

        outputs = OrderedDict()
        handles = []
        for m in modules:
            outputs[id(m)] = None

            def func(mod, inp, out):
                outputs[id(mod)] = out.detach().cpu()

            handles.append(m.register_forward_hook(func))
        try:
            model(inputs, modal=modal)
        except TypeError:
            model(inputs)
        for h in handles:
            h.remove()
        return list(outputs.values())


def extract_pcb_feature(model, inputs, modules=None):
    model.eval()
    inputs = to_torch(inputs)
    if torch.cuda.is_available():
        inputs = inputs.cuda(non_blocking=True)
    with torch.no_grad():
        if modules is None:
            outputs = model(inputs)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            return outputs.detach().cpu()

        outputs = OrderedDict()
        handles = []
        for m in modules:
            outputs[id(m)] = None

            def func(mod, inp, out):
                outputs[id(mod)] = out.detach().cpu()

            handles.append(m.register_forward_hook(func))
        model(inputs)
        for h in handles:
            h.remove()
        return list(outputs.values())
