import torchdiffeq
import torch

class ODEFunc(torch.nn.Module):
    def __init__(self, model):
        super(ODEFunc, self).__init__()
        self.model = model

    def forward(self, t, x):
        # `t` is a scalar 0-d tensor provided by torchdiffeq; expand it
        # to a column vector of shape [batch, 1] to match `x`.
        batch = x.shape[0]
        t_col = t.unsqueeze(0).expand(batch, 1).to(x.dtype).to(x.device)
        return self.model(x, t_col)


def _integration_kwargs(config):
    method = getattr(config, "ode_method", "dopri5")
    kwargs = {"method": method}
    if method == "dopri5":
        kwargs["rtol"] = getattr(config, "rtol", 1e-5)
        kwargs["atol"] = getattr(config, "atol", 1e-5)
    return kwargs


def infer(model, x, config):
    ode_func = ODEFunc(model)
    t = torch.linspace(0, 1, steps=config.num_steps).to(config.device)
    flow_output = torchdiffeq.odeint(ode_func, x, t, **_integration_kwargs(config))
    return flow_output
