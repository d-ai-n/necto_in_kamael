from typing import Any, Tuple

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from typing import Optional

import numpy as np
import torch
from torch.nn.init import xavier_uniform_

from earl_pytorch import EARLPerceiver, ControlsPredictorDiscrete
from torch import nn
from torch.nn import Linear, Sequential, ReLU

from earl_pytorch.util.util import mlp
# from training.parser import NectoAction
from abc import ABC, abstractmethod

from torch import nn
import torch as th

class Policy(nn.Module, ABC):
    def __init__(self, deterministic=False):
        super().__init__()
        self.deterministic = deterministic

    @abstractmethod
    def forward(self, *args, **kwargs): raise NotImplementedError

    @abstractmethod
    def get_action_distribution(self, obs): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def sample_action(distribution, deterministic=None): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def log_prob(distribution, selected_action): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def entropy(distribution, selected_action): raise NotImplementedError

    @abstractmethod
    def env_compatible(self, action): raise NotImplementedError


class DiscretePolicy(Policy):
    def __init__(self, net: nn.Module, shape: Tuple[int, ...] = (3,) * 5 + (2,) * 3, deterministic=False):
        super().__init__(deterministic)
        self.net = net
        self.shape = shape

    def forward(self, obs):
        logits = self.net(obs)
        return logits

    def get_action_distribution(self, obs):
        if isinstance(obs, np.ndarray):
            obs = th.from_numpy(obs).float()
        elif isinstance(obs, tuple):
            obs = tuple(o if isinstance(o, th.Tensor) else th.from_numpy(o).float() for o in obs)

        logits = self(obs)

        if isinstance(logits, th.Tensor):
            logits = (logits,)

        max_shape = max(self.shape)
        logits = th.stack(
            [
                l
                if l.shape[-1] == max_shape
                else F.pad(l, pad=(0, max_shape - l.shape[-1]), value=float("-inf"))
                for l in logits
            ],
            dim=1
        )

        return Categorical(logits=logits)

    def sample_action(
            self,
            distribution: Categorical,
            deterministic=None
    ):
        if deterministic is None:
            deterministic = self.deterministic
        if deterministic:
            action_indices = th.argmax(distribution.logits, dim=-1)
        else:
            action_indices = distribution.sample()

        return action_indices

    def log_prob(self, distribution: Categorical, selected_action):
        log_prob = distribution.log_prob(selected_action).sum(dim=-1)
        return log_prob

    def entropy(self, distribution: Categorical, selected_action):
        entropy = distribution.entropy().sum(dim=-1)
        return entropy

    def env_compatible(self, action):
        if isinstance(action, th.Tensor):
            action = action.numpy()
        return action


def _parse_bin(b, endpoint=True):
    if isinstance(b, int):
        b = np.linspace(-1, 1, b, endpoint=endpoint)
    else:
        b = np.array(b)
    return b


def _subdivide(lo, hi, depth=0):
    # Add points to a grid of size [lo, hi] x [lo, hi]
    # alternating between square and diamond steps as in the diamond-square algorithm
    # Basically, if we have:
    # •   •   •
    #
    # •   •   •
    #
    # •   •   •
    # then we add points to the grid like this:
    # •   •   •
    #   •   •
    # •   •   •
    #   •   •
    # •   •   •
    # and then like this:
    # • • • • •
    # • • • • •
    # • • • • •
    # • • • • •
    # • • • • •
    # instead of going straight from the first grid to the third grid
    if depth < 0:
        return
    # Square step
    count = 1 + 2 ** (depth // 2)
    bins, delta = np.linspace(lo, hi, count, retstep=True)
    for nx in bins:
        for ny in bins:
            yield nx, ny
    # Diamond step, just shift the square step diagonally and ignore those that exceed hi
    if depth % 2 == 1:
        bins = bins[:-1] + delta / 2
        for nx in bins:
            for ny in bins:
                yield nx, ny


class CrossReRanker(nn.Module):
    """Re-scores (state, topK-action) pairs with a small MLP.
       Input:
         z_s: [..., D]
         z_a_topk: [..., K, D]
       Output:
         scores: [..., K] in (-1, 1) by tanh
    """
    def __init__(self, emb_dim: int, hidden: int = 256, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.activatefn = nn.Identity()

    def forward(self, z_s: torch.Tensor, z_a_topk: torch.Tensor) -> torch.Tensor:
        K = z_a_topk.size(-2)
        s = z_s.unsqueeze(-2).expand(*z_a_topk.shape[:-2], K, z_s.size(-1))  # [..., K, D]
        x = torch.cat([s, z_a_topk], dim=-1).contiguous()                    # [..., K, 2D]
        logits = self.mlp(x).squeeze(-1)       
        scores = self.activatefn(logits)                              # [..., K]
        return scores

class ControlsPredictorDot(nn.Module):
    def __init__(self, in_features, features=32, layers=1, actions=None,rerank_k = 7,rerank_hidden = 256,rerank_dropout = 0.0,init_temp = 0.07):
        super().__init__()
        if actions is None:
            self.actions = torch.from_numpy(Agent.make_lookup_table()).float()
            # self.actions = torch.from_numpy(AdvancedLookupTableAction.make_lookup_table()).float()
        else:
            self.actions = torch.from_numpy(actions).float()
        self.net = mlp(8, in_features, layers, features)  # Default 8->256->32
        self.emb_convertor = nn.Linear(in_features, features)
        self.reranker = CrossReRanker(features, hidden=rerank_hidden, dropout=rerank_dropout)
        self.rerank_k = rerank_k
        self.logit_scale = nn.Parameter(torch.tensor(math.log(max(1.0 / max(init_temp, 1e-6), 1e-3)),dtype=torch.float32))
    
    def _get_action_embeddings(self, actions: Optional[torch.Tensor], device, dtype):
        if actions is None:
            act = self.actions.to(device=device, dtype=dtype)        # [N, 8]
        else:
            act = actions.to(device=device, dtype=dtype)              # [N, 8] or [B, N, 8]
        act_emb = self.net(act)                                       # [N, F] or [B, N, F]
        return F.normalize(act_emb, dim=-1, eps=1e-7)

    def _ensure_state_shape(self, player_emb: torch.Tensor) -> tuple[torch.Tensor, bool]:
        # Accept [B, D] or [B, P, D]; internally use [B, P, D]
        squeezed = False
        if player_emb.dim() == 2:
            player_emb = player_emb.unsqueeze(1)  # [B, 1, D]
            squeezed = True
        return player_emb, squeezed

    def forward(self, player_emb: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        device = player_emb.device
        dtype  = player_emb.dtype

        # state embedding
        player_emb = self.emb_convertor(player_emb)                   # [B, D] or [B, P, D] -> [..., F]
        player_emb, squeeze_back = self._ensure_state_shape(player_emb)
        player_emb = F.normalize(player_emb, dim=-1, eps=1e-7)        # [B, P, F]

        # action embedding
        act_emb = self._get_action_embeddings(actions, device, dtype) # [N, F] or [B, N, F]

        # scale
        scale = self.logit_scale.exp().clamp(1e-6, 1e2).to(dtype)

        # ---- base dot-product logits ----
        if act_emb.dim() == 2:
            # [N, F] vs [B, P, F] -> [B, P, N]
            logits = scale * torch.einsum("nf,bpf->bpn", act_emb, player_emb)
        else:
            # [B, N, F] vs [B, P, F] -> [B, P, N]
            logits = scale * torch.einsum("bnf,bpf->bpn", act_emb, player_emb)

        # no rerank
        if not self.rerank_k or self.rerank_k <= 0:
            return logits.squeeze(1) if squeeze_back else logits

        # ---- Top-K rerank ----
        B, P, N = logits.shape
        K = min(self.rerank_k, N)
        vals, idx = logits.topk(k=K, dim=-1)                          # [B, P, K]

        # gather topK action embeddings as [B, P, K, F]
        if act_emb.dim() == 2:
            # broadcast index on a fixed LUT
            # idx: [B, P, K] -> flat gather
            flat_idx = idx.reshape(-1)                                # [B*P*K]
            z_a_topk = act_emb.index_select(0, flat_idx)              # [B*P*K, F]
            z_a_topk = z_a_topk.view(B, P, K, -1)                     # [B, P, K, F]
        else:
            # act_emb: [B, N, F]
            idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, act_emb.size(-1))   # [B, P, K, F]
            z_a_topk = torch.gather(
                act_emb.unsqueeze(1).expand(-1, P, -1, -1),  # [B, P, N, F]
                dim=2, index=idx_exp
            )  # -> [B, P, K, F]

        # reranker expects [..., F] and [..., K, F]
        z_s = player_emb                                              # [B, P, F]
        cross_scores = self.reranker(z_s, z_a_topk).to(dtype)         # [B, P, K]
        cross_scores = scale * cross_scores

        # scatter add back into logits
        logits_scatter = logits.clone()
        logits_scatter.scatter_add_(dim=-1, index=idx, src=cross_scores)

        return logits_scatter.squeeze(1) if squeeze_back else logits_scatter


def get_actor(rerank_k: int = 16, rerank_hidden: int = 256,init_temp: float = 0.07, rerank_dropout: float = 0.0):
    # split = (3,) * 2 + (2,) * 3
    # return DiscretePolicy(
    #     Sequential(Linear(107, 128), Linear(128, 128), Linear(128, 128), ControlsPredictorDiscrete(128, split)), split)
    split = (350,)
    return DiscretePolicy(Necto(EARLPerceiver(256, 4, 8, 1, query_features=33, key_value_features=25 + 30, return_weights=True),
                                ControlsPredictorDot(in_features=256,features=32,layers=1,actions=None,rerank_k=rerank_k,rerank_hidden=rerank_hidden,rerank_dropout=rerank_dropout,init_temp=init_temp)), split)


class Necto(nn.Module):  # Wraps earl + an output and takes only a single input
    def __init__(self, earl, output):
        super().__init__()
        self.earl = earl
        self.relu = ReLU()
        self.output = output
        self._reset_parameters()

    def _reset_parameters(self):
        r"""Initiate parameters in the transformer model. Taken from PyTorch Transformer impl"""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(self, inp):
        q, kv, m = inp
        res = self.earl(q, kv, m)
        weights = None
        if isinstance(res, tuple):
            res, weights = res
        res = self.output(self.relu(res))
        if isinstance(res, tuple):
            res = tuple(r[:, 0, :] for r in res)
        else:
            res = res[:, 0, :]
        if weights is None:
            return res
        return res, weights

class Agent:
    def __init__(self):
        cur_dir = os.path.dirname(os.path.realpath(__file__))
        # with open(os.path.join(cur_dir, "nexto-model.pt"), 'rb') as f:
        #     self.actor = torch.jit.load(f)
        self.actor = get_actor()

        self.actor.load_state_dict(torch.load('rerank5600.pt', map_location='cpu')['actor_state_dict'])
        torch.set_num_threads(1)
        self._lookup_table = self.make_lookup_table()
        self.state = None

    @staticmethod
    def make_lookup_table():
        """
        Generate a reduced-size discrete action lookup table for Rocket League.

        This function enumerates a compact set of possible actions for both ground and aerial
        situations, using coarse discretization levels for throttle, steer, yaw, pitch, and roll.
        It combines these with binary flags for boost, jump, and handbrake, applying simple
        filtering rules to remove redundant or unrealistic actions.

        Ground actions:
            - THROTTLE_5, STEER_5 bins
            - boost and handbrake binary flags
            - skip non-full-throttle boost actions

        Aerial actions:
            - PITCH_EDGES_5, YAW_EDGES_5, ROLL_EDGES_5 bins
            - jump and boost binary flags
            - skip yaw when jumping (except for sideflip)
            - skip actions identical to ground set
            - enable handbrake for certain wavedash-like motions

        Returns:
            np.ndarray: Array of shape (350, 8), where each row is:
                [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
        """
        actions = []
        
        THROTTLE_5 = np.array([-1.00, 0.00, 0.537255, 0.87451, 1.00])
        STEER_5 = np.array([-1.00, -0.50, 0.00, 0.50, 1.00])
        YAW_EDGES_5   = np.array([-1.00, -0.30, 0, 0.30, 1.00])
        PITCH_EDGES_5   = np.array([-1.00, -0.30, 0, 0.30, 1.00])
        ROLL_EDGES_5   = np.array([-1.00, -0.30, 0, 0.30, 1.00])
        
        # Ground
        for throttle in THROTTLE_5:
            for steer in STEER_5:
                for boost in (0, 1):
                    for handbrake in (0, 1):
                        if boost == 1 and throttle != 1:
                            continue
                        actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
        # Aerial
        for pitch in PITCH_EDGES_5:
            for yaw in YAW_EDGES_5:
                for roll in ROLL_EDGES_5:
                    for jump in (0, 1):
                        for boost in (0, 1):
                            if jump == 1 and yaw != 0:  # Only need roll for sideflip
                                continue
                            if pitch == roll == jump == 0:  # Duplicate with ground
                                continue
                            # Enable handbrake for potential wavedashes
                            handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                            actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])

        return np.array(actions)

    def act(self, state, beta):
        state = tuple(torch.from_numpy(s).float() for s in state)

        with torch.no_grad():
            out, weights = self.actor.net(state)
        self.state = state

        out = (out,)
        max_shape = max(o.shape[-1] for o in out)
        logits = torch.stack(
            [
                l
                if l.shape[-1] == max_shape
                else F.pad(l, pad=(0, max_shape - l.shape[-1]), value=float("-inf"))
                for l in out
            ],
            dim=1
        )

        # beta = 0.5
        if beta == 1:
            actions = np.argmax(logits, axis=-1)
        elif beta == -1:
            actions = np.argmin(logits, axis=-1)
        else:
            if beta == 0:
                logits[torch.isfinite(logits)] = 0
            else:
                logits *= math.log((beta + 1) / (1 - beta), 3)
            dist = Categorical(logits=logits)
            actions = dist.sample()

        # print(Categorical(logits=logits).sample())
        parsed = self._lookup_table[actions.numpy().item()]

        return parsed, weights