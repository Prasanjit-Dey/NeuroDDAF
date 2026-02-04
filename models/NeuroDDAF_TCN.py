import time
import torch
import torch.nn as nn
from ode_func import ODEFunc
from diffeq_solver import DiffeqSolver
from utils import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class EncoderAttrs:
    def __init__(self, adj_mx, **model_kwargs):
        self.adj_mx = adj_mx
        self.num_nodes = adj_mx.shape[0]
        self.num_edges = (adj_mx > 0.).sum()
        self.gcn_step = int(model_kwargs.get('gcn_step', 2))
        self.filter_type = model_kwargs.get('filter_type')
        self.num_rnn_layers = int(model_kwargs.get('num_rnn_layers', 1))
        self.rnn_units = int(model_kwargs.get('rnn_units'))
        self.latent_dim = int(model_kwargs.get('latent_dim', 4))

class MonteCarloDropout(nn.Dropout):
    def forward(self, input):
        return super().forward(input)

class FourierPDE(nn.Module):
    def __init__(self, latent_dim, modes, num_nodes):
        super().__init__()
        self.modes = modes
        self.latent_dim = latent_dim
        self.num_nodes = num_nodes
        self.weight = nn.Parameter(torch.randn(modes, latent_dim, dtype=torch.cfloat))

    def forward(self, x):
        T, S, B, total_dim = x.size()
        D = self.latent_dim
        N = self.num_nodes
        x = x.reshape(T, S, B, N, D).permute(0, 3, 1, 2, 4)  # [T, N, S, B, D]

        xf = torch.fft.rfft(x, dim=0, norm='ortho')  # [M, N, S, B, D]
        xf = xf[:self.modes]

        out = xf * self.weight[:, None, None, None, :]  # [M, N, S, B, D]
        out = torch.fft.irfft(out, n=T, dim=0, norm='ortho')

        out = out.permute(0, 2, 3, 1, 4).reshape(T, S, B, -1)
        return out

class EvidentialGating(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )

    def forward(self, h_diff, h_adv, gamma):
        x = torch.cat([h_diff, h_adv, gamma], dim=-1)  # [..., 3D]
        return self.gate(x)  # [..., 1]

class NeuroDDAF_TCN(nn.Module, EncoderAttrs):
    def __init__(self, adj_mx, edge_index, edge_attr, logger, **model_kwargs):
        nn.Module.__init__(self)
        EncoderAttrs.__init__(self, adj_mx, **model_kwargs)
        self._logger = logger

        self.encoder_z0 = Encoder_z0_TCN(adj_mx, **model_kwargs)
        self.n_traj_samples = int(model_kwargs.get('n_traj_samples', 1))
        self.ode_method = model_kwargs.get('ode_method', 'dopri5')
        self.atol = float(model_kwargs.get('odeint_atol', 1e-4))
        self.rtol = float(model_kwargs.get('odeint_rtol', 1e-3))
        self.num_gen_layer = int(model_kwargs.get('gen_layers', 1))
        self.ode_gen_dim = int(model_kwargs.get('gen_dim', 64))
        self.horizon = int(model_kwargs.get('horizon', 1))
        self.out_feat = int(model_kwargs.get('output_dim', 1))
        self.save_latent = bool(model_kwargs.get('save_latent', False))

        self.edge_index = edge_index
        self.edge_attr = edge_attr

        self.dropout = MonteCarloDropout(p=0.1)
        self.decoder = Decoder(self.out_feat, adj_mx, self.num_nodes, self.num_edges).to(device)
        self.fourier_pde = FourierPDE(self.latent_dim, modes=8, num_nodes=self.num_nodes).to(device)
        self.evidential_gate = EvidentialGating(self.latent_dim).to(device)

    def forward(self, inputs, labels=None, batches_seen=None):
        first_point_mu, first_point_std, last_wind_vars = self.encoder_z0(inputs)

        means_z0 = first_point_mu.repeat(self.n_traj_samples, 1, 1)
        sigma_z0 = first_point_std.repeat(self.n_traj_samples, 1, 1)
        first_point_enc = sample_standard_gaussian(means_z0, sigma_z0)

        time_steps_to_predict = torch.linspace(0, 1, steps=self.horizon).to(device)

        odefunc = ODEFunc(last_wind_vars, self.ode_gen_dim, self.latent_dim, self.adj_mx,
                          self.edge_index, self.edge_attr, self.gcn_step, self.num_nodes,
                          filter_type=self.filter_type).to(device)

        self.diffeq_solver = DiffeqSolver(odefunc, self.ode_method, self.latent_dim,
                                          odeint_rtol=self.rtol, odeint_atol=self.atol)
        sol_ys, fe = self.diffeq_solver(first_point_enc, time_steps_to_predict)

        if self.save_latent:
            self.latent_feat = torch.mean(sol_ys.detach(), axis=1)

        sol_ys = self.dropout(sol_ys)
        pde_out = self.fourier_pde(sol_ys)

        T, S, B, _ = sol_ys.size()
        D = self.latent_dim
        N = self.num_nodes

        sol_ys = sol_ys.reshape(T, S, B, N, D)
        pde_out = pde_out.reshape(T, S, B, N, D)
        gamma = torch.rand_like(pde_out)

        alpha = self.evidential_gate(pde_out, sol_ys, gamma)
        pde_final = -alpha * torch.tanh(pde_out) - (1 - alpha) * torch.tanh(sol_ys)
        pde_final = pde_final.reshape(T, S, B, N * D)

        outputs = self.decoder(pde_final)

        if batches_seen == 0:
            self._logger.info("Total trainable parameters {}".format(count_parameters(self)))

        return outputs, fe


class Encoder_z0_TCN(nn.Module, EncoderAttrs):
    def __init__(self, adj_mx, **model_kwargs):
        super().__init__()
        EncoderAttrs.__init__(self, adj_mx, **model_kwargs)

        self.input_var = int(model_kwargs.get('input_var', 3))
        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.latent_dim = int(model_kwargs.get('latent_dim', 4))
        self.rnn_units = int(model_kwargs.get('rnn_units', 64))

        self.tcn = nn.Sequential(
            nn.Conv1d(self.input_var, self.rnn_units, kernel_size=3, padding=2, dilation=1),
            nn.ReLU(),
            nn.Conv1d(self.rnn_units, self.rnn_units, kernel_size=3, padding=4, dilation=2),
            nn.ReLU(),
            nn.Conv1d(self.rnn_units, self.rnn_units, kernel_size=3, padding=8, dilation=4),
            nn.ReLU()
        )

        self.hiddens_to_z0 = nn.Sequential(
            nn.Linear(self.rnn_units, 50),
            nn.Tanh(),
            nn.Linear(50, self.latent_dim * 2)
        )
        init_network_weights(self.hiddens_to_z0)

    def forward(self, inputs):
        seq_len, batch_size = inputs.size(0), inputs.size(1)
        inputs = inputs.reshape(seq_len, batch_size, self.num_nodes, self.input_var)
        inputs = inputs.permute(1, 2, 3, 0)  # [B, N, C, T]
        inputs = inputs.reshape(batch_size * self.num_nodes, self.input_var, seq_len)  # [BN, C, T]

        conv_out = self.tcn(inputs)  # [BN, rnn_units, T]
        last_output = conv_out[:, :, -1]  # [BN, rnn_units]
        last_output = last_output.reshape(batch_size, self.num_nodes, -1)

        last_wind_vars = inputs[:, -2:, -1].reshape(batch_size, self.num_nodes, -1)

        mean, std = split_last_dim(self.hiddens_to_z0(last_output))
        mean = mean.reshape(batch_size, -1)
        std = std.reshape(batch_size, -1).abs()

        return mean.unsqueeze(0), std.unsqueeze(0), last_wind_vars

class Decoder(nn.Module):
    def __init__(self, output_dim, adj_mx, num_nodes, num_edges):
        super().__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim

    def forward(self, inputs):
        T, S, B, total = inputs.size()
        inputs = inputs.reshape(T, S, B, self.num_nodes, -1)
        inputs = inputs.permute(0, 1, 2, 4, 3).unsqueeze(-1)
        inputs = inputs.expand(-1, -1, -1, -1, -1, self.output_dim)

        outputs = torch.mean(torch.mean(inputs, dim=3), dim=1)
        outputs = outputs.reshape(T, B, -1)
        return outputs

# Final build function for dynamic import
def build_model(adj_mx, edge_index, edge_attr, logger, model_kwargs):
    return NeuroDDAF_TCN(adj_mx, edge_index, edge_attr, logger, **model_kwargs)                