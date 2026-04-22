import torch
import numpy as np
import torch.nn.functional as F
from utils import torch_mod, invert_transform_bisect, make_plaq_masks,mixture_tan_transform, mixture_tan_transform_logJ, make_2d_link_active_stripes
from action import compute_u1_plaq
def stack_rectangular_features(x):
    feat_1x1 = torch.stack((torch.cos(x), torch.sin(x)), dim=1)
    
    x_right = torch.roll(x, -1, dims=-1)
    rect_h = x + x_right
    feat_rect_h = torch.stack((torch.cos(rect_h), torch.sin(rect_h)), dim=1)
    
    x_down = torch.roll(x, -1, dims=-2)
    rect_v = x + x_down
    feat_rect_v = torch.stack((torch.cos(rect_v), torch.sin(rect_v)), dim=1)
    
    return torch.cat((feat_1x1, feat_rect_h, feat_rect_v), dim=1)

class NCPPlaqCouplingLayer(torch.nn.Module):
    def __init__(self, net, *, mask_shape, mask_mu, mask_off,
                 inv_prec=1e-6, inv_max_iter=1000,
                 s_init=2.0, t_init=0.2, alpha_init=0.3):
        super().__init__()
        assert len(mask_shape) == 2, (
            f'NCPPlaqCouplingLayer is implemented only in 2D, mask shape {mask_shape} is invalid')
        masks = make_plaq_masks(mask_shape, mask_mu, mask_off)
        self.register_buffer("mask_frozen", masks['frozen'].to(dtype=torch.float32))
        self.register_buffer("mask_active", masks['active'].to(dtype=torch.float32))
        self.register_buffer("mask_passive", masks['passive'].to(dtype=torch.float32))
        self.net = net
        self.inv_prec = inv_prec
        self.inv_max_iter = inv_max_iter
        # learnable global scales + gate
        self.s_log_scale = torch.nn.Parameter(torch.tensor(np.log(np.exp(s_init) - 1.0), dtype=torch.float32))
        self.t_log_scale = torch.nn.Parameter(torch.tensor(np.log(np.exp(t_init) - 1.0), dtype=torch.float32))
        self.alpha_logit = torch.nn.Parameter(torch.tensor(np.log(alpha_init/(1.0 - alpha_init)), dtype=torch.float32))

    def _st_params(self):
        s_scale = F.softplus(self.s_log_scale)
        t_scale = F.softplus(self.t_log_scale)
        alpha   = torch.sigmoid(self.alpha_logit)
        return s_scale, t_scale, alpha

    def forward(self, x):
        m_f = self.mask_frozen.to(dtype=x.dtype, device=x.device)
        m_a = self.mask_active.to(dtype=x.dtype, device=x.device)
        m_p = self.mask_passive.to(dtype=x.dtype, device=x.device)

        x2 = m_f * x
        features = stack_rectangular_features(x2)
        net_out = self.net(features)
        assert net_out.shape[1] >= 2, 'CNN must output n_mix (s_i) + 1 (t) channels'
        s_raw, t_raw = net_out[:,:-1], net_out[:,-1]
        
        #NEW clamping
        #s_raw = torch.clamp(s_raw, -5, 5)
        #t_raw = torch.clamp(t_raw, -5, 5)

        s_scale, t_scale, alpha = self._st_params()
        s = alpha * s_scale * torch.tanh(s_raw)
        t = alpha * t_scale * torch.tanh(t_raw)

        x1 = m_a * x
        x1u = x1.unsqueeze(1)

        local_logJ = m_a * mixture_tan_transform_logJ(x1u, s)
        axes = tuple(range(1, len(local_logJ.shape)))
        logJ = torch.sum(local_logJ, dim=axes)

        fx1 = m_a * mixture_tan_transform(x1u, s).squeeze(1)
        fx = m_a * torch_mod(fx1 + t) + m_p * x + m_f * x
        return fx, logJ

    def reverse(self, fx):
        m_f = self.mask_frozen.to(dtype=fx.dtype, device=fx.device)
        m_a = self.mask_active.to(dtype=fx.dtype, device=fx.device)
        m_p = self.mask_passive.to(dtype=fx.dtype, device=fx.device)

        fx2 = m_f * fx
        features= stack_rectangular_features(fx2)
        net_out = self.net(features)
        assert net_out.shape[1] >= 2, 'CNN must output n_mix (s_i) + 1 (t) channels'
        s_raw, t_raw = net_out[:,:-1], net_out[:,-1]
        
        #s_raw = torch.clamp(s_raw, -5, 5)
        #t_raw = torch.clamp(t_raw, -5, 5)

        s_scale, t_scale, alpha = self._st_params()
        s = alpha * s_scale * torch.tanh(s_raw)
        t = alpha * t_scale * torch.tanh(t_raw)

        x1 = torch_mod(m_a * (fx - t).unsqueeze(1))
        transform = lambda x: m_a * mixture_tan_transform(x, s)
        x1 = invert_transform_bisect(x1, f=transform, tol=self.inv_prec, max_iter=self.inv_max_iter)

        local_logJ = m_a * mixture_tan_transform_logJ(x1, s)
        axes = tuple(range(1, len(local_logJ.shape)))
        logJ = -torch.sum(local_logJ, dim=axes)

        x1 = x1.squeeze(1)
        x = m_a * x1 + m_p * fx + m_f * fx2
        return x, logJ
    
class GaugeEquivCouplingLayer(torch.nn.Module):
    """U(1) gauge equiv coupling layer defined by `plaq_coupling` acting on plaquettes.""" 
    def __init__(self, *, lattice_shape, mask_mu, mask_off, plaq_coupling):
        super().__init__()
        link_mask_shape = (len(lattice_shape),) + lattice_shape
        active = make_2d_link_active_stripes(link_mask_shape, mask_mu, mask_off)
        self.register_buffer("active_mask", active.to(dtype=torch.float32))
        self.plaq_coupling = plaq_coupling
    def forward(self, x):
        m = self.active_mask.to(dtype=x.dtype)
        plaq = compute_u1_plaq(x, mu=0, nu=1)
        new_plaq, logJ = self.plaq_coupling(plaq)
        delta_plaq = new_plaq - plaq
        delta_links = torch.stack((delta_plaq, -delta_plaq), dim=1) # signs for U vs Udagger
        fx = m * torch_mod(delta_links + x) + (1 - m) * x
        return fx, logJ
    def reverse(self, fx):
        m = self.active_mask.to(dtype=fx.dtype)
        new_plaq = compute_u1_plaq(fx, mu=0, nu=1)
        plaq, logJ = self.plaq_coupling.reverse(new_plaq)
        delta_plaq = plaq - new_plaq
        delta_links = torch.stack((delta_plaq, -delta_plaq), dim=1) # signs for U vs Udagger
        x = m * torch_mod(delta_links + fx) + (1 - m) * fx
        return x, logJ
    
def make_conv_net(*, hidden_sizes, kernel_size, in_channels, out_channels, use_final_tanh):
    """
    NEW WITH DILATION AND LEAKY @0.2
    """
    sizes = [in_channels] + hidden_sizes + [out_channels]
    assert kernel_size % 2 == 1, 'kernel size must be odd to maintain symmetry'
    
    net = []
    for i in range(len(sizes) - 1):

        dilation = 2**(i % 3) 
        
        padding_val = (dilation * (kernel_size - 1)) // 2
        
        conv = torch.nn.Conv2d(
            sizes[i], 
            sizes[i+1], 
            kernel_size, 
            padding=padding_val, 
            dilation=dilation, 
            stride=1, 
            padding_mode='circular' # attenzioneee
        )
        
        if i != len(sizes) - 2:
            # Hidden layers
            net.append(conv)
            net.append(torch.nn.LeakyReLU()) 
        else:
            # Output layer
            if use_final_tanh:
                net.append(torch.nn.Sequential(conv, torch.nn.Tanh()))
            else:
                net.append(conv)
                
    return torch.nn.Sequential(*net)

def make_u1_equiv_layers(*, n_layers, n_mixture_comps, lattice_shape, hidden_sizes, kernel_size):
    layers = []
    for i in range(n_layers):
    # periodically loop through all arrangements of maskings
        mu = i % 2
        off = (i//2) % 4
        n_channels = 6 # x - > (cos(x), sin(x))
        out_channels = n_mixture_comps + 1 # for mixture s and t, respectively
        net = make_conv_net(in_channels=n_channels, out_channels=out_channels,
            hidden_sizes=hidden_sizes, kernel_size=kernel_size,
            use_final_tanh=False)
        plaq_coupling = NCPPlaqCouplingLayer(
            net, mask_shape=lattice_shape, mask_mu=mu, mask_off=off, alpha_init=0.6)
        link_coupling = GaugeEquivCouplingLayer(
            lattice_shape=lattice_shape, mask_mu=mu, mask_off=off,
            plaq_coupling=plaq_coupling)
        layers.append(link_coupling)
    return torch.nn.ModuleList(layers)
def apply_flow_to_prior(prior, coupling_layers, *, batch_size):
    x = prior.sample_n(batch_size)
    logq = prior.log_prob(x)
    for layer in coupling_layers:
        x, logJ = layer.forward(x)
        logq = logq - logJ
    return x, logq

class U1Flow(torch.nn.Module):
    def __init__(self, layers, prior):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.prior = prior
    def forward(self, z):
        logq = self.prior.log_prob(z)
        x = z
        for layer in self.layers:
            x, logJ = layer.forward(x)
            logq = logq - logJ
        return x, logq
    def sample(self, batch_size):
        z = self.prior.sample_n(batch_size).to(next(self.parameters()).device)
        return self.forward(z)
