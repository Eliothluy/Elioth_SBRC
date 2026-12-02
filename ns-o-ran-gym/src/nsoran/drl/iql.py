"""Discrete Implicit Q-Learning (IQL) and Safe-IQL for offline cell sleep control.

Decision D4 of the approved plan: the five PPO rows of Table I are trained
with a genuine offline RL algorithm instead of replaying PPO on a static
dataset (online PPO on a frozen replay buffer degenerates into reward-weighted
behaviour cloning).  The DQN row keeps the paper's REM-DQN + CQL agent.

The implementation follows Kostrikov, Nair & Levine, *Offline Reinforcement
Learning with Implicit Q-Learning* (ICLR 2022), specialised to the finite
action space of this problem:

* two Q-networks ``Q1``/``Q2`` with Polyak-averaged target networks
  ``Q1_target``/``Q2_target`` trained with Bellman TD against online ``V(s')``;
* a value network ``V`` trained with the expectile loss
  ``|tau - 1[Q_target_min - V < 0]| * (Q_target_min - V)^2``, approximating the
  ``tau``-quantile of the Q distribution without querying unseen actions;
* a policy network trained with advantage-weighted regression (AWR),
  ``exp(beta * (Q_target_min - V)) * log pi(a|s)``, clipped at ``max_weight``,
  with its own weight-decayed Adam optimiser;
* optional Safe-IQL decoupled cost critics (``Qc1``, ``Qc2``, ``Vc``) trained on
  raw QoS violation cost, policy-conditioned dual updates, and inference-time
  safe action filtering.

Training is fully offline: mini-batches come from an
:class:`~nsoran.drl.offline.OfflineDataset` and no ns-3 process is involved.
Importing this module requires PyTorch; ``import nsoran.drl`` does not import
it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

try:  # optional dependency group: drl
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - exercised only without deps
    raise ImportError(
        "nsoran.drl.iql requires PyTorch and numpy. Install the DRL extras "
        "with `pip install -e '.[drl]'` or `pip install -r requirements-drl.txt`."
    ) from exc

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EARLY_STOP_PATIENCE,
    DEFAULT_EVAL_FREQ,
    DEFAULT_MIN_TIMESTEPS,
    DEFAULT_TOTAL_TIMESTEPS,
    N_ACTIONS,
    STATE_DIM,
)
from .offline import OfflineDataset, split_dataset
from .qos import LagrangeMultiplier, QoSConstraint
from .rem_dqn import OfflineReplayBuffer, _resolve_device, _torch_load


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class IQLConfig:
    """Hyper-parameters of the discrete IQL agent.

    ``tau`` is the expectile of the value loss (``0.5`` is the mean, ``>0.5``
    is optimistic).  ``beta`` is the inverse temperature of the AWR policy
    loss and ``max_weight`` clips its importance weight.  ``target_update`` is
    the soft-update rate of the target value network.  ``batch_size`` is kept
    here so checkpoints are self-contained.
    """

    obs_dim: int = STATE_DIM
    n_actions: int = N_ACTIONS
    hidden_dims: Tuple[int, ...] = (256, 256)

    gamma: float = 0.99
    lr: float = 3e-4
    tau: float = 0.7
    beta: float = 1.0
    max_weight: float = 100.0
    target_update: float = 0.005
    grad_clip: float = 10.0
    policy_weight_decay: float = 1e-4
    policy_entropy_coef: float = 0.0

    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "auto"
    seed: Optional[int] = None

    # E1: explicit QoS constraint (see ``nsoran.drl.qos``).  ``None`` on both
    # thresholds disables the constrained objective and reproduces the
    # unconstrained IQL baseline.
    qos_throughput_min: Optional[float] = None
    qos_rlf_max: Optional[float] = None
    qos_throughput_scale: Optional[float] = None
    qos_rlf_scale: Optional[float] = None
    qos_lambda_lr: float = 0.01
    qos_lambda_init: float = 0.0
    qos_lambda_max: float = 100.0
    qos_tolerance: float = 0.0

    # Safe-IQL: decoupled cost critics Qc1/Qc2/Vc + policy-conditioned dual
    # ascent + inference-time feasibility filter.  ``cost_tau`` < 0.5 learns the
    # optimistic/safe lower expectile of cost (exact dual of reward tau > 0.5).
    use_cost_critic: bool = False
    cost_tau: float = 0.3
    safe_action_filter: bool = True

    # State layout/calibration metadata used by the evaluator on live ns-3.
    state_variant: str = "full"
    state_calibration_file: Optional[str] = None

    def __post_init__(self) -> None:
        self.obs_dim = int(self.obs_dim)
        self.n_actions = int(self.n_actions)
        self.hidden_dims = tuple(int(d) for d in self.hidden_dims)
        if self.obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive.")
        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive sizes.")
        if not 0.0 < self.tau < 1.0:
            raise ValueError("tau must be in (0, 1).")
        if self.beta <= 0.0:
            raise ValueError("beta must be positive.")
        if self.max_weight <= 0.0:
            raise ValueError("max_weight must be positive.")
        if not 0.0 < self.target_update <= 1.0:
            raise ValueError("target_update must be in (0, 1].")
        if self.lr <= 0.0:
            raise ValueError("lr must be positive.")
        if self.policy_weight_decay < 0.0:
            raise ValueError("policy_weight_decay must be >= 0.")
        if self.policy_entropy_coef < 0.0:
            raise ValueError("policy_entropy_coef must be >= 0.")
        if not 0.0 < self.cost_tau < 1.0:
            raise ValueError("cost_tau must be in (0, 1).")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.gamma < 0.0 or self.gamma > 1.0:
            raise ValueError("gamma must be in [0, 1].")
        # E1 validation is delegated to QoSConstraint so the training CLI and
        # the evaluator reject the same invalid thresholds.
        constraint = self.qos_constraint()
        if self.use_cost_critic and constraint is None:
            raise ValueError(
                "use_cost_critic=True requires qos_throughput_min and/or qos_rlf_max."
            )

    def qos_constraint(self) -> Optional[QoSConstraint]:
        """Return the E1 constraint, or ``None`` when QoS is disabled."""

        constraint = QoSConstraint(
            throughput_min=self.qos_throughput_min,
            rlf_max=self.qos_rlf_max,
            throughput_scale=self.qos_throughput_scale,
            rlf_scale=self.qos_rlf_scale,
            lambda_lr=self.qos_lambda_lr,
            lambda_init=self.qos_lambda_init,
            lambda_max=self.qos_lambda_max,
            tolerance=self.qos_tolerance,
        )
        return constraint if constraint.enabled else None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "IQLConfig":
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def _mlp(input_dim: int, hidden_dims: Tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    previous = int(input_dim)
    for width in hidden_dims:
        layers.append(nn.Linear(previous, int(width)))
        layers.append(nn.ReLU())
        previous = int(width)
    layers.append(nn.Linear(previous, int(output_dim)))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class IQLAgent:
    """Discrete Implicit Q-Learning (and Safe-IQL) agent (offline training only)."""

    def __init__(
        self,
        config: Optional[Union[IQLConfig, Mapping[str, Any]]] = None,
        **overrides: Any,
    ) -> None:
        if config is None:
            resolved = IQLConfig(**overrides)
        elif isinstance(config, IQLConfig):
            resolved = replace(config, **overrides) if overrides else config
        elif isinstance(config, Mapping):
            values = dict(config)
            values.update(overrides)
            resolved = IQLConfig.from_dict(values)
        else:
            raise TypeError(
                "config must be IQLConfig, mapping or None, got "
                f"{type(config).__name__}."
            )
        self.config = resolved
        self.device = _resolve_device(resolved.device)
        if resolved.seed is not None:
            np.random.seed(int(resolved.seed))
            torch.manual_seed(int(resolved.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(resolved.seed))

        self.q1 = _mlp(resolved.obs_dim, resolved.hidden_dims, resolved.n_actions).to(
            self.device
        )
        self.q2 = _mlp(resolved.obs_dim, resolved.hidden_dims, resolved.n_actions).to(
            self.device
        )
        self.q1_target = _mlp(
            resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
        ).to(self.device)
        self.q2_target = _mlp(
            resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
        ).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.q1_target.eval()
        self.q2_target.eval()
        for parameter in self.q1_target.parameters():
            parameter.requires_grad_(False)
        for parameter in self.q2_target.parameters():
            parameter.requires_grad_(False)

        self.value = _mlp(resolved.obs_dim, resolved.hidden_dims, 1).to(self.device)
        self.policy = _mlp(
            resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
        ).to(self.device)

        # Decoupled optimisers: weight decay regularises the AWR policy logits
        # without distorting Q/V scale calibration.
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=resolved.lr,
        )
        self.v_optimizer = torch.optim.Adam(
            self.value.parameters(),
            lr=resolved.lr,
        )
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=resolved.lr,
            weight_decay=resolved.policy_weight_decay,
        )

        # Safe-IQL cost critics: estimate cumulative QoS violations separately
        # from reward so Q_r/V_r never shift with lambda updates.
        self.qc1: Optional[nn.Sequential] = None
        self.qc2: Optional[nn.Sequential] = None
        self.qc1_target: Optional[nn.Sequential] = None
        self.qc2_target: Optional[nn.Sequential] = None
        self.vc: Optional[nn.Sequential] = None
        self.cost_optimizer: Optional[torch.optim.Optimizer] = None
        if resolved.use_cost_critic:
            self.qc1 = _mlp(
                resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
            ).to(self.device)
            self.qc2 = _mlp(
                resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
            ).to(self.device)
            self.qc1_target = _mlp(
                resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
            ).to(self.device)
            self.qc2_target = _mlp(
                resolved.obs_dim, resolved.hidden_dims, resolved.n_actions
            ).to(self.device)
            self.qc1_target.load_state_dict(self.qc1.state_dict())
            self.qc2_target.load_state_dict(self.qc2.state_dict())
            self.qc1_target.eval()
            self.qc2_target.eval()
            for parameter in self.qc1_target.parameters():
                parameter.requires_grad_(False)
            for parameter in self.qc2_target.parameters():
                parameter.requires_grad_(False)
            self.vc = _mlp(resolved.obs_dim, resolved.hidden_dims, 1).to(self.device)
            self.cost_optimizer = torch.optim.Adam(
                list(self.qc1.parameters())
                + list(self.qc2.parameters())
                + list(self.vc.parameters()),
                lr=resolved.lr,
            )

        self.global_step = 0
        self._rng = np.random.default_rng(resolved.seed)

        # E1: the Lagrangian multiplier is a learned dual variable, not a
        # fixed reward weight.  It is restored from the checkpoint below.
        self.qos_constraint = resolved.qos_constraint()
        self.lagrange: Optional[LagrangeMultiplier] = (
            LagrangeMultiplier(self.qos_constraint)
            if self.qos_constraint is not None
            else None
        )

    # -- inference -----------------------------------------------------------

    @torch.no_grad()
    def q_values(
        self, observations: Union[np.ndarray, torch.Tensor], *, target: bool = False
    ) -> torch.Tensor:
        """Return ``min(Q1, Q2)`` for every action (target networks optional)."""

        tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        q1_net = self.q1_target if target else self.q1
        q2_net = self.q2_target if target else self.q2
        return torch.minimum(q1_net(tensor), q2_net(tensor))

    @torch.no_grad()
    def cost_values(
        self, observations: Union[np.ndarray, torch.Tensor], *, target: bool = True
    ) -> torch.Tensor:
        """Return conservative ``max(Qc1, Qc2)`` discounted cost estimates."""

        if not self.config.use_cost_critic or self.qc1 is None or self.qc2 is None:
            raise RuntimeError("cost_values requires use_cost_critic=True.")
        tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        qc1_net = self.qc1_target if (target and self.qc1_target is not None) else self.qc1
        qc2_net = self.qc2_target if (target and self.qc2_target is not None) else self.qc2
        return torch.maximum(qc1_net(tensor), qc2_net(tensor))

    @torch.no_grad()
    def value_of(self, observations: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return self.value(tensor).reshape(-1)

    @torch.no_grad()
    def act(
        self,
        observation: np.ndarray,
        *,
        step: Optional[int] = None,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Union[int, np.ndarray]:
        """Select greedy policy action(s), with optional Safe-IQL filtering.

        When ``use_cost_critic`` and ``safe_action_filter`` are both enabled,
        candidate actions whose normalised per-step expected cost
        ``(1 - gamma) * max(Qc1_target, Qc2_target)`` exceeds
        ``qos_tolerance`` are masked out; if every action violates the bound in
        the current state, the lowest-cost action is chosen as a fallback.
        """

        del step, deterministic, rng
        single = np.asarray(observation).ndim == 1
        observations = np.atleast_2d(np.asarray(observation, dtype=np.float32))
        if observations.shape[1] != self.config.obs_dim:
            raise ValueError(
                f"observation must have {self.config.obs_dim} features, got "
                f"{observations.shape[1]}."
            )
        obs_tensor = torch.as_tensor(observations, device=self.device)
        logits = self.policy(obs_tensor)
        if (
            self.config.use_cost_critic
            and self.config.safe_action_filter
            and self.qos_constraint is not None
            and self.qc1_target is not None
            and self.qc2_target is not None
        ):
            scale = max(1.0 - float(self.config.gamma), 1e-3)
            qc_all = torch.maximum(
                self.qc1_target(obs_tensor), self.qc2_target(obs_tensor)
            )
            step_cost = scale * qc_all
            feasible = step_cost <= float(self.config.qos_tolerance)
            has_feasible = feasible.any(dim=1)
            safe_logits = logits.masked_fill(~feasible, float("-inf"))
            feasible_actions = safe_logits.argmax(dim=1)
            fallback_actions = step_cost.argmin(dim=1)
            actions = torch.where(has_feasible, feasible_actions, fallback_actions)
        else:
            actions = logits.argmax(dim=1)
        values = actions.cpu().numpy().astype(np.int64)
        return int(values[0]) if single else values

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = True,
    ) -> Tuple[Any, None]:
        """Stable-Baselines-style prediction used by ``evaluate.py``.

        Returns ``(action, None)`` so the evaluation loop can share the PPO
        branch.  Batched observations return a batch of actions.
        """

        del state, episode_start
        single = np.asarray(observation).ndim == 1
        action = self.act(observation, deterministic=deterministic)
        if single:
            return int(action), None
        return np.asarray(action, dtype=np.int64), None

    # -- losses --------------------------------------------------------------

    def _to_tensors(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        required = (
            "observations",
            "actions",
            "rewards",
            "next_observations",
            "terminals",
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise KeyError(f"Batch is missing keys: {', '.join(missing)}.")
        observations = torch.as_tensor(
            np.asarray(batch["observations"], dtype=np.float32),
            device=self.device,
        )
        next_observations = torch.as_tensor(
            np.asarray(batch["next_observations"], dtype=np.float32),
            device=self.device,
        )
        actions = torch.as_tensor(
            np.asarray(batch["actions"], dtype=np.int64), device=self.device
        ).reshape(-1, 1)
        rewards = torch.as_tensor(
            np.asarray(batch["rewards"], dtype=np.float32), device=self.device
        ).reshape(-1)
        terminals = torch.as_tensor(
            np.asarray(batch["terminals"], dtype=np.float32), device=self.device
        ).reshape(-1)
        tensors = {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "terminals": terminals,
        }
        if self.qos_constraint is not None:
            raw = batch.get("raw_components")
            if raw is None:
                raise KeyError(
                    "E1 QoS training requires batch['raw_components']; convert "
                    "the dataset with examples/collect_real_dataset.py so the "
                    "raw KPM components are stored."
                )
            cost = torch.as_tensor(
                self.qos_constraint.cost(raw),
                dtype=torch.float32,
                device=self.device,
            )
            # In Safe-IQL the cost signal trains Qc1/Qc2/Vc instead of shifting
            # reward rewards, preventing target instability under dual updates.
            if not self.config.use_cost_critic:
                tensors["rewards"] = rewards - self.lagrange.penalty(cost)
            tensors["qos_cost"] = cost
        return tensors

    def compute_losses(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        """Compute the Q, value, optional cost-critic, and policy losses.

        Public so the expectile/AWR/Safe-IQL losses can be unit-tested without a
        full training loop.
        """

        tensors = self._to_tensors(batch)
        observations = tensors["observations"]
        actions = tensors["actions"]
        rewards = tensors["rewards"]
        next_observations = tensors["next_observations"]
        terminals = tensors["terminals"]

        with torch.no_grad():
            v_next = self.value(next_observations).reshape(-1)
            bootstrap = rewards + self.config.gamma * (1.0 - terminals) * v_next

        q1 = self.q1(observations).gather(1, actions).reshape(-1)
        q2 = self.q2(observations).gather(1, actions).reshape(-1)
        q_loss = 0.5 * (F.mse_loss(q1, bootstrap) + F.mse_loss(q2, bootstrap))

        # Canonical IQL expectile regression of V against target min(Q1_t, Q2_t).
        with torch.no_grad():
            q_min_target = (
                torch.minimum(
                    self.q1_target(observations), self.q2_target(observations)
                )
                .gather(1, actions)
                .reshape(-1)
            )
        value = self.value(observations).reshape(-1)
        difference = q_min_target - value
        expectile_weight = torch.where(
            difference > 0.0,
            torch.full_like(difference, self.config.tau),
            torch.full_like(difference, 1.0 - self.config.tau),
        )
        value_loss = (expectile_weight * difference.pow(2)).mean()

        metrics: Dict[str, torch.Tensor] = {
            "q_loss": q_loss,
            "value_loss": value_loss,
            "q_min_mean": q_min_target.mean(),
            "value_mean": value.mean().detach(),
        }

        if self.config.use_cost_critic:
            assert (
                self.qc1 is not None
                and self.qc2 is not None
                and self.qc1_target is not None
                and self.qc2_target is not None
                and self.vc is not None
            )
            qos_cost = tensors["qos_cost"]
            with torch.no_grad():
                vc_next = self.vc(next_observations).reshape(-1)
                cost_bootstrap = (
                    qos_cost + self.config.gamma * (1.0 - terminals) * vc_next
                )
            qc1_a = self.qc1(observations).gather(1, actions).reshape(-1)
            qc2_a = self.qc2(observations).gather(1, actions).reshape(-1)
            qc_loss = 0.5 * (
                F.mse_loss(qc1_a, cost_bootstrap) + F.mse_loss(qc2_a, cost_bootstrap)
            )

            with torch.no_grad():
                qc_max_target_all = torch.maximum(
                    self.qc1_target(observations), self.qc2_target(observations)
                )
                qc_max_target = qc_max_target_all.gather(1, actions).reshape(-1)
            vc_val = self.vc(observations).reshape(-1)
            c_diff = qc_max_target - vc_val
            c_weight = torch.where(
                c_diff > 0.0,
                torch.full_like(c_diff, self.config.cost_tau),
                torch.full_like(c_diff, 1.0 - self.config.cost_tau),
            )
            vc_loss = (c_weight * c_diff.pow(2)).mean()

            lam = float(self.lagrange.value) if self.lagrange is not None else 0.0
            advantage = (
                (q_min_target - value.detach()) - lam * (qc_max_target - vc_val.detach())
            ).clamp(-50.0, 50.0)
            metrics["qc_loss"] = qc_loss
            metrics["vc_loss"] = vc_loss
            metrics["qc_max_mean"] = qc_max_target.mean()
            metrics["vc_mean"] = vc_val.mean().detach()
        else:
            qc_loss = None
            vc_loss = None
            qc_max_target_all = None
            advantage = (q_min_target - value.detach()).clamp(-50.0, 50.0)

        # Advantage-weighted regression on the dataset actions.
        weights = torch.exp(self.config.beta * advantage).clamp(
            max=self.config.max_weight
        )
        policy_logits = self.policy(observations)
        log_probabilities = F.log_softmax(policy_logits, dim=1)
        log_probability = log_probabilities.gather(1, actions).reshape(-1)
        policy_loss = -(weights * log_probability).mean()
        if self.config.policy_entropy_coef > 0.0:
            probs = log_probabilities.exp()
            entropy = -(probs * log_probabilities).sum(dim=1).mean()
            policy_loss = policy_loss - float(self.config.policy_entropy_coef) * entropy
        else:
            probs = None

        total_loss = q_loss + value_loss + policy_loss
        if qc_loss is not None and vc_loss is not None:
            total_loss = total_loss + qc_loss + vc_loss
            with torch.no_grad():
                action_probs = F.softmax(policy_logits, dim=1) if probs is None else probs
                scale = max(1.0 - float(self.config.gamma), 1e-3)
                policy_expected_cost = (
                    scale * (action_probs * qc_max_target_all).sum(dim=1)
                ).mean()
            metrics["policy_expected_cost"] = policy_expected_cost

        metrics["policy_loss"] = policy_loss
        metrics["total_loss"] = total_loss
        metrics["advantage_mean"] = advantage.mean().detach()
        metrics["weight_mean"] = weights.mean().detach()
        if "qos_cost" in tensors:
            metrics["qos_cost_mean"] = tensors["qos_cost"].mean().detach()
            metrics["lagrange_multiplier"] = torch.as_tensor(
                float(self.lagrange.value), device=self.device
            )
        return metrics

    @torch.no_grad()
    def validation_loss(self, batch: Mapping[str, Any]) -> Dict[str, float]:
        """Evaluate the losses without gradient updates."""

        was_training = self.q1.training
        self.q1.eval()
        self.q2.eval()
        self.value.eval()
        self.policy.eval()
        if self.config.use_cost_critic:
            assert self.qc1 is not None and self.qc2 is not None and self.vc is not None
            self.qc1.eval()
            self.qc2.eval()
            self.vc.eval()
        losses = self.compute_losses(batch)
        self.q1.train(was_training)
        self.q2.train(was_training)
        self.value.train(was_training)
        self.policy.train(was_training)
        if self.config.use_cost_critic:
            assert self.qc1 is not None and self.qc2 is not None and self.vc is not None
            self.qc1.train(was_training)
            self.qc2.train(was_training)
            self.vc.train(was_training)
        return {key: float(value.detach().cpu()) for key, value in losses.items()}

    # -- optimisation --------------------------------------------------------

    def _online_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = (
            list(self.q1.parameters())
            + list(self.q2.parameters())
            + list(self.value.parameters())
            + list(self.policy.parameters())
        )
        if self.config.use_cost_critic and self.qc1 is not None and self.qc2 is not None and self.vc is not None:
            params += (
                list(self.qc1.parameters())
                + list(self.qc2.parameters())
                + list(self.vc.parameters())
            )
        return params

    def update(
        self,
        batch: Mapping[str, Any],
        step: Optional[int] = None,
        *,
        record_lambda_history: bool = True,
    ) -> Dict[str, float]:
        """One gradient update across decoupled critic, value, cost and policy nets."""

        del step
        self.q1.train()
        self.q2.train()
        self.value.train()
        self.policy.train()
        if self.config.use_cost_critic:
            assert self.qc1 is not None and self.qc2 is not None and self.vc is not None
            self.qc1.train()
            self.qc2.train()
            self.vc.train()

        losses = self.compute_losses(batch)
        self.q_optimizer.zero_grad(set_to_none=True)
        self.v_optimizer.zero_grad(set_to_none=True)
        self.policy_optimizer.zero_grad(set_to_none=True)
        if self.cost_optimizer is not None:
            self.cost_optimizer.zero_grad(set_to_none=True)

        losses["total_loss"].backward()
        if self.config.grad_clip and self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self._online_parameters(), self.config.grad_clip
            )
        self.q_optimizer.step()
        self.v_optimizer.step()
        self.policy_optimizer.step()
        if self.cost_optimizer is not None:
            self.cost_optimizer.step()

        self.global_step += 1
        self.soft_update_target(self.config.target_update)

        metrics = {key: float(value.detach().cpu()) for key, value in losses.items()}
        # Dual ascent: Safe-IQL uses the expected cost of the learned policy
        # pi(a|s), fixing offline dual divergence; standard Lagrangian falls
        # back to the dataset batch cost.
        if self.lagrange is not None:
            dual_cost_key = (
                "policy_expected_cost"
                if self.config.use_cost_critic
                else "qos_cost_mean"
            )
            if dual_cost_key in metrics:
                self.lagrange.update(
                    metrics[dual_cost_key], record_history=record_lambda_history
                )
                metrics["lagrange_multiplier"] = float(self.lagrange.value)
        metrics["global_step"] = float(self.global_step)
        return metrics

    @torch.no_grad()
    def update_target(self) -> None:
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        if (
            self.config.use_cost_critic
            and self.qc1 is not None
            and self.qc2 is not None
            and self.qc1_target is not None
            and self.qc2_target is not None
        ):
            self.qc1_target.load_state_dict(self.qc1.state_dict())
            self.qc2_target.load_state_dict(self.qc2.state_dict())

    @torch.no_grad()
    def soft_update_target(self, tau: float) -> None:
        pairs = [
            (self.q1_target, self.q1),
            (self.q2_target, self.q2),
        ]
        if (
            self.config.use_cost_critic
            and self.qc1 is not None
            and self.qc2 is not None
            and self.qc1_target is not None
            and self.qc2_target is not None
        ):
            pairs.extend([(self.qc1_target, self.qc1), (self.qc2_target, self.qc2)])
        for target_net, online_net in pairs:
            for target_parameter, online_parameter in zip(
                target_net.parameters(), online_net.parameters()
            ):
                target_parameter.mul_(1.0 - tau).add_(online_parameter, alpha=tau)

    # -- persistence ---------------------------------------------------------

    def save(
        self,
        path: Union[str, os.PathLike],
        *,
        include_optimizer: bool = True,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "format_version": 2,
            "algo": "iql",
            "config": self.config.as_dict(),
            "q1_state_dict": self.q1.state_dict(),
            "q2_state_dict": self.q2.state_dict(),
            "q1_target_state_dict": self.q1_target.state_dict(),
            "q2_target_state_dict": self.q2_target.state_dict(),
            "value_state_dict": self.value.state_dict(),
            "policy_state_dict": self.policy.state_dict(),
            "global_step": self.global_step,
        }
        if self.config.use_cost_critic:
            assert (
                self.qc1 is not None
                and self.qc2 is not None
                and self.qc1_target is not None
                and self.qc2_target is not None
                and self.vc is not None
            )
            payload.update(
                {
                    "qc1_state_dict": self.qc1.state_dict(),
                    "qc2_state_dict": self.qc2.state_dict(),
                    "qc1_target_state_dict": self.qc1_target.state_dict(),
                    "qc2_target_state_dict": self.qc2_target.state_dict(),
                    "vc_state_dict": self.vc.state_dict(),
                }
            )
        if self.lagrange is not None:
            payload["lagrange_multiplier"] = self.lagrange.state_dict()
        if include_optimizer:
            payload["q_optimizer_state_dict"] = self.q_optimizer.state_dict()
            payload["v_optimizer_state_dict"] = self.v_optimizer.state_dict()
            payload["policy_optimizer_state_dict"] = self.policy_optimizer.state_dict()
            if self.cost_optimizer is not None:
                payload["cost_optimizer_state_dict"] = self.cost_optimizer.state_dict()
        if extra:
            payload["extra"] = dict(extra)
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        path: Union[str, os.PathLike],
        *,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "IQLAgent":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"IQL checkpoint not found: {path}")
        payload = _torch_load(path, map_location or "cpu")
        if not isinstance(payload, Mapping) or "policy_state_dict" not in payload:
            raise ValueError(f"{path} is not an IQL checkpoint.")
        config_values = payload.get("config", {})
        config = IQLConfig.from_dict(config_values)
        agent = cls(config)
        agent.q1.load_state_dict(payload["q1_state_dict"])
        agent.q2.load_state_dict(payload["q2_state_dict"])
        agent.value.load_state_dict(payload["value_state_dict"])
        agent.policy.load_state_dict(payload["policy_state_dict"])
        if "q1_target_state_dict" in payload and "q2_target_state_dict" in payload:
            agent.q1_target.load_state_dict(payload["q1_target_state_dict"])
            agent.q2_target.load_state_dict(payload["q2_target_state_dict"])
        else:
            agent.update_target()

        if agent.config.use_cost_critic:
            assert (
                agent.qc1 is not None
                and agent.qc2 is not None
                and agent.qc1_target is not None
                and agent.qc2_target is not None
                and agent.vc is not None
            )
            if "qc1_state_dict" in payload and "qc2_state_dict" in payload:
                agent.qc1.load_state_dict(payload["qc1_state_dict"])
                agent.qc2.load_state_dict(payload["qc2_state_dict"])
            if "vc_state_dict" in payload:
                agent.vc.load_state_dict(payload["vc_state_dict"])
            if "qc1_target_state_dict" in payload and "qc2_target_state_dict" in payload:
                agent.qc1_target.load_state_dict(payload["qc1_target_state_dict"])
                agent.qc2_target.load_state_dict(payload["qc2_target_state_dict"])
            else:
                agent.update_target()

        for attr, key in (
            ("q_optimizer", "q_optimizer_state_dict"),
            ("v_optimizer", "v_optimizer_state_dict"),
            ("policy_optimizer", "policy_optimizer_state_dict"),
            ("cost_optimizer", "cost_optimizer_state_dict"),
        ):
            opt = getattr(agent, attr, None)
            if opt is not None and key in payload:
                try:
                    opt.load_state_dict(payload[key])
                    for optimizer_state in opt.state.values():
                        for state_key, state_val in optimizer_state.items():
                            if isinstance(state_val, torch.Tensor):
                                optimizer_state[state_key] = state_val.to(agent.device)
                except (ValueError, KeyError):
                    # Inference only needs the network weights.
                    pass
        agent.global_step = int(payload.get("global_step", 0))
        if agent.lagrange is not None and "lagrange_multiplier" in payload:
            agent.lagrange.load_state_dict(payload["lagrange_multiplier"])
        return agent


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def train_iql(
    dataset: OfflineDataset,
    *,
    agent_config: Optional[Any] = None,
    iql_config: Optional[Union[IQLConfig, Mapping[str, Any]]] = None,
    output_dir: Union[str, os.PathLike] = "runs/iql",
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    batch_size: Optional[int] = None,
    eval_freq: int = DEFAULT_EVAL_FREQ,
    patience: int = DEFAULT_EARLY_STOP_PATIENCE,
    min_timesteps: int = DEFAULT_MIN_TIMESTEPS,
    early_stop: bool = True,
    val_fraction: float = 0.1,
    seed: int = 0,
    log_freq: int = 1000,
    checkpoint_freq: Optional[int] = None,
    verbose: int = 1,
    **config_overrides: Any,
) -> Dict[str, Any]:
    """Train discrete IQL (or Safe-IQL) offline with critic-loss checkpointing.

    ``total_timesteps`` is interpreted as the number of gradient updates
    (offline training does not consume environment steps).  Model selection and
    optional early stopping track ``validation_critic_loss = q_loss + value_loss``
    (plus ``qc_loss + vc_loss`` when ``use_cost_critic=True``) so AWR policy-loss
    drift does not trigger premature stopping before Q/V convergence.
    """

    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive.")
    if eval_freq <= 0:
        raise ValueError("eval_freq must be positive.")
    if patience <= 0:
        raise ValueError("patience must be positive.")
    if min_timesteps < 0:
        raise ValueError("min_timesteps must be >= 0.")

    dataset.validate()
    config_values: Dict[str, Any] = {}
    if iql_config is not None:
        if isinstance(iql_config, IQLConfig):
            config_values = iql_config.as_dict()
        elif isinstance(iql_config, Mapping):
            config_values = dict(iql_config)
        else:
            raise TypeError("iql_config must be IQLConfig, mapping or None.")
    config_values.update(config_overrides)
    if batch_size is not None:
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive.")
        config_values["batch_size"] = int(batch_size)
    config_values.setdefault("batch_size", DEFAULT_BATCH_SIZE)
    config_values.setdefault("seed", seed)
    config = IQLConfig.from_dict(config_values)
    if config.qos_constraint() is not None and dataset.raw_components is None:
        raise ValueError(
            "E1 QoS training requires dataset.raw_components; convert the "
            "dataset with examples/collect_real_dataset.py (it now stores "
            "both normalised and raw reward components)."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset = split_dataset(
        dataset, val_fraction=val_fraction, seed=seed
    )
    train_buffer = OfflineReplayBuffer.from_dataset(train_dataset, seed=seed)
    val_buffer = OfflineReplayBuffer.from_dataset(val_dataset, seed=seed + 1)
    validation_batch = val_buffer.sample(
        min(len(val_buffer), max(config.batch_size, 512))
    )

    agent = IQLAgent(config)
    best_validation_critic = float("inf")
    best_validation_total = float("inf")
    evaluations_without_improvement = 0
    history: List[Dict[str, Any]] = []
    lambda_checkpoints: List[float] = (
        [float(agent.lagrange.value)] if agent.lagrange is not None else []
    )
    best_path = output_dir / "best_model.pt"
    final_path = output_dir / "final_model.pt"
    started = time.time()
    stopped_early = False

    if verbose:
        print(
            f"[IQL] training on {len(train_dataset)} transitions "
            f"({train_dataset.num_episodes} episodes), validation on "
            f"{len(val_dataset)} transitions ({val_dataset.num_episodes} episodes)"
        )
        print(f"[IQL] device={agent.device} config={config.as_dict()}")

    for step in range(1, int(total_timesteps) + 1):
        batch = train_buffer.sample(config.batch_size)
        metrics = agent.update(batch, step=step, record_lambda_history=False)

        should_evaluate = (
            step >= min_timesteps
            and (step % eval_freq == 0 or step == int(total_timesteps))
        )
        if should_evaluate:
            validation = agent.validation_loss(validation_batch)
            val_critic = (
                validation["q_loss"]
                + validation["value_loss"]
                + validation.get("qc_loss", 0.0)
                + validation.get("vc_loss", 0.0)
            )
            best_validation_total = min(
                best_validation_total, validation["total_loss"]
            )
            improved = val_critic < best_validation_critic - 1e-9
            if improved:
                best_validation_critic = val_critic
                evaluations_without_improvement = 0
                agent.save(best_path)
            else:
                evaluations_without_improvement += 1

            if agent.lagrange is not None:
                lambda_checkpoints.append(float(agent.lagrange.value))

            record = {
                "step": step,
                "train_q_loss": metrics["q_loss"],
                "train_value_loss": metrics["value_loss"],
                "train_policy_loss": metrics["policy_loss"],
                "train_total_loss": metrics["total_loss"],
                "validation_q_loss": validation["q_loss"],
                "validation_value_loss": validation["value_loss"],
                "validation_policy_loss": validation["policy_loss"],
                "validation_critic_loss": val_critic,
                "validation_total_loss": validation["total_loss"],
                "best_validation_critic_loss": best_validation_critic,
                "best_validation_total_loss": best_validation_total,
                "evaluations_without_improvement": (
                    evaluations_without_improvement
                ),
            }
            if config.use_cost_critic:
                record["train_qc_loss"] = metrics.get("qc_loss")
                record["train_vc_loss"] = metrics.get("vc_loss")
                record["validation_qc_loss"] = validation.get("qc_loss")
                record["validation_vc_loss"] = validation.get("vc_loss")
                record["policy_expected_cost"] = metrics.get("policy_expected_cost")
                record["lagrange_multiplier"] = (
                    None if agent.lagrange is None else float(agent.lagrange.value)
                )
            history.append(record)
            if verbose:
                print(
                    f"[IQL] step {step}: val_critic={val_critic:.6f} "
                    f"val_total={validation['total_loss']:.6f} "
                    f"best_critic={best_validation_critic:.6f} "
                    f"no_improve={evaluations_without_improvement}/{patience}"
                )
            if early_stop and evaluations_without_improvement >= patience:
                stopped_early = True
                if verbose:
                    print(
                        f"[IQL] early stopping at step {step} after "
                        f"{patience} evaluations without improvement."
                    )
                break
        elif verbose and (step == 1 or step % log_freq == 0):
            print(
                f"[IQL] step {step}: q={metrics['q_loss']:.5f} "
                f"v={metrics['value_loss']:.5f} "
                f"pi={metrics['policy_loss']:.5f}"
            )

        if checkpoint_freq and step % checkpoint_freq == 0:
            agent.save(output_dir / f"checkpoint_step_{step}.pt")

    if not best_path.exists():
        agent.save(best_path)
    if agent.lagrange is not None and (
        not lambda_checkpoints or lambda_checkpoints[-1] != float(agent.lagrange.value)
    ):
        lambda_checkpoints.append(float(agent.lagrange.value))
    agent.save(final_path)
    summary = {
        "algo": "iql",
        "iql_config": config.as_dict(),
        "requested_steps": int(total_timesteps),
        "completed_steps": int(agent.global_step),
        "batch_size": int(config.batch_size),
        "early_stop_enabled": bool(early_stop),
        "early_stopped": stopped_early,
        "evaluations_without_improvement": evaluations_without_improvement,
        "patience": int(patience),
        "min_timesteps": int(min_timesteps),
        "eval_freq": int(eval_freq),
        "best_validation_critic_loss": (
            None if not history else float(best_validation_critic)
        ),
        "best_validation_total_loss": (
            None if not history else float(best_validation_total)
        ),
        "history": history,
        "best_model_path": str(best_path) if best_path.exists() else None,
        "final_model_path": str(final_path),
        "train_transitions": len(train_dataset),
        "validation_transitions": len(val_dataset),
        "train_episodes": train_dataset.num_episodes,
        "validation_episodes": val_dataset.num_episodes,
        "qos": (
            None
            if config.qos_constraint() is None
            else {
                "constraint": config.qos_constraint().as_dict(),
                "dataset": config.qos_constraint().summary(
                    dataset.raw_components
                ),
                "use_cost_critic": bool(config.use_cost_critic),
                "safe_action_filter": bool(config.safe_action_filter),
                "lambda_final": float(agent.lagrange.value),
                "lambda_history": lambda_checkpoints,
            }
        ),
        "duration_seconds": round(time.time() - started, 3),
    }
    if agent_config is not None:
        if hasattr(agent_config, "as_dict"):
            summary["paper_agent"] = agent_config.as_dict()
        elif isinstance(agent_config, Mapping):
            summary["paper_agent"] = dict(agent_config)
    _write_json(output_dir / "training_summary.json", summary)
    return summary


__all__ = [
    "IQLConfig",
    "IQLAgent",
    "train_iql",
]
