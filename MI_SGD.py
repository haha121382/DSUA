import torch
from torch.optim.optimizer import Optimizer, required


class MI_SGD(Optimizer):
    """Momentum Iterative FGSM / MI-SGD optimizer for universal perturbation learning.

    Matches Eqs. (14)-(15) in the DSUA paper when momentum=1.0, dampening=0.0, sign=True:
        g_t = g_{t-1} + grad / ||grad||_1
        delta_{t+1} = clip_{[-eps, eps]}(delta_t - alpha * sign(g_t))
    """

    def __init__(
        self,
        params,
        lr=required,
        momentum=1.0,
        dampening=0.0,
        weight_decay=0.0,
        nesterov=False,
        max_eps=8.0 / 255.0,
    ):
        if lr is not required and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            sign=True,
        )
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super(MI_SGD, self).__init__(params, defaults)
        self.max_eps = max_eps

    def __setstate__(self, state):
        super(MI_SGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault("nesterov", False)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            nesterov = group["nesterov"]
            lr = group["lr"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.detach().clone()
                if group["sign"]:
                    l1_norm = d_p.abs().sum().clamp(min=1e-12)
                    d_p = d_p / l1_norm
                if weight_decay != 0:
                    d_p.add_(p.data, alpha=weight_decay)
                if momentum != 0:
                    param_state = self.state[p]
                    if "momentum_buffer" not in param_state:
                        buf = param_state["momentum_buffer"] = torch.zeros_like(p.data)
                        buf.mul_(momentum).add_(d_p)
                    else:
                        buf = param_state["momentum_buffer"]
                        buf.mul_(momentum).add_(d_p, alpha=1.0 - dampening)
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf

                if group["sign"]:
                    p.data.add_(d_p.sign(), alpha=-lr)
                    p.data.clamp_(-self.max_eps, self.max_eps)
                else:
                    p.data.add_(d_p, alpha=-lr)

        return loss
