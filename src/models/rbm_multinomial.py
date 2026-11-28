# SPDX-License-Identifier: MIT
# src/models/rbm_multinomial.py

"""Module that defines the RBM_multinomial class."""

import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class RBM_multinomial(nn.Module):
    """RBM with categorical visible and binary hidden units.

    This class implements an RBM which models the visible units as a random
    variable sampled from a multinomial distribution defined via the softmax
    function. It learns data distributions using Contrastive Divergence (CD),
    Persistent Contrastive Divergence (PCD), or Parallel Tempering (PT) with
    Maximum likelihood estimation (MLE). It supports both Gibbs sampling and
    Langevin dynamics for MCMC.

    Notes:
        - Visible units v are represented by one-hot vectors.
        - Contains a function to update parameters for just one batch.
        - Calculates data visible energy and model visible energy.
        - Difference between data and model visible energies is recorded.
        - One-step reconstruction cross-entropy is used as a training metric.

    Attributes:
        n_visible: Number of visisble units.
        n_hidden: Number of hidden units.
        n_class: Number of categories.
        W: Weight matrix between visible and hidden units.
        v_bias: Bias vector for visible units.
        h_bias: Bias vector for visible units.
        vW: Velocity/Momentum vector for Weight matrix updates when using momentum.
        vv_bias: Velocity/Momentum vector for visible unit bias updates when using momentum
        vh_bias: Velocity/Momentum vector for hidden unit bias updates when using momentum
        persistent_v: Persistent visible-state used for persistent
            contrastive divergence (PCD).
        persistent_v_pt: Persistent visible-state used for parallel tempering (PT).
        pt_index_history: Dictionary recording the position history of each original PT chain as chains are swapped.
        pt_chain_perm: List mapping each current PT chain position to its original chain index.
        pt_betas: Tensor containing the inverse temperature for each PT chain, with shape [pt_n_chains].
        pt_swap_acceptance: Running acceptance rate of PT chain swaps.
        pt_swap_attempts: Number of PT chain-swap attempts accumulated so far.
        pt_betas: A tensor of shape [pt_n_chains * batch_size, 1]. Inverse temperatures used during parallel tempering (PT)
        mean_field: Whether to use mean-field updates for the visible units.
            (Currently not implemented)

    **Reference**:
        Kai Zhang and Sora Sakai,
        *Restricted Boltzmann Machines in Physics: Concepts, Theories, and Applications*.
        Throughout this module, this work is referred to as "the paper".
    """

    def __init__(
        self, n_class: int, n_visible: int, n_hidden: int, mf: bool = False
    ):
        """Initiate the RBM_multinomial class.

        Args:
            n_visible: Number of visisble units.
            n_hidden: Number of hidden units.
            n_class: Number of categories for each visisble unit.
            mf: Whether Mean-field is used when computing visible units
                from hidden units (Currently unused).
        """
        super(RBM_multinomial, self).__init__()
        self.n_visible = n_visible  # nv
        self.n_hidden = n_hidden  # nh
        self.n_class = n_class  # C

        # Model parameters
        self.W = nn.Parameter(
            torch.randn(n_hidden, n_visible * n_class) * 0.01
        )  # (nh, nv*C)
        # self.W = nn.Parameter(torch.rand(n_hidden, n_visible*n_class) * 1.00 - 0.5)
        self.v_bias = nn.Parameter(torch.zeros(n_visible * n_class))  # (nv*C, )
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))  # (nh, )

        # Define momentums
        self.register_buffer("vW", torch.zeros_like(self.W))
        self.register_buffer("vv_bias", torch.zeros_like(self.v_bias))
        self.register_buffer("vh_bias", torch.zeros_like(self.h_bias))

        # Initialize persistent chain
        self.register_buffer("persistent_v", None)
        self.register_buffer("persistent_v_pt", None)
        self.pt_index_history = None
        self.pt_chain_perm = None
        self.pt_betas = None
        self.pt_max_T = None
        self.pt_swap_acceptance = None
        self.pt_swap_attempts = None
        self.mean_field = mf

    @staticmethod
    def visible_energy(
        v: torch.Tensor,
        v_bias: torch.Tensor,
        W: torch.Tensor,
        h_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the visible energy E(v) from arguments and visible units.

        This static method is used to compute the visible energy from the given
        arguments and visible units. It is equivalent to the instance method
        ``visible_energy(...)`` but does not require an instance of the class
        to be called. It is used in the Parallel Tempering (PT) algorithm to
        compute the visible energy of the persistent chains at different
        temperatures.

        Args:
            v: Batch of visible layer state vectors.
            v_bias: Bias vector for visible units.
            W: Weight matrix between visible and hidden units.
            h_bias: Bias vector for hidden units.

        Returns:
            Batch of visible energies computed from v.
        """
        v = v.reshape(-1, W.shape[1])  # Reshape to [batch_size, nv*C]
        vbias_term = v @ v_bias
        hidden_term = torch.sum(F.softplus(F.linear(v, W, h_bias)), dim=1)
        return -vbias_term - hidden_term

    def xi(self, v: torch.Tensor) -> torch.Tensor:
        """Compute the hidden pre-activation vector from the visible units.

        Note the implementation is equivalent to the formulation in the paper, but
        uses batched row vectors instead of individual column vectors. The paper
        uses e to deonte the one-hot representation of the visisble units.

        **Equations**:
            Mathematical (Paper, Section 3.3):
                ξ(v) = We  # Eq. (44)

            Implementation:
                ξ(v) = vWᵀ + c

        **Shapes**:
            Mathematical (Paper):
                e: ``[nv*C]``
                W: ``[nh, nv*C]``
                ξ(v): ``[nh]``

            Implementation:
                Input (v): ``[batch_size, nv*C]``
                W: ``[nh, nv*C]``
                c: ``[nh]``
                Output (ξ(v)): ``[batch_size, nh]``

        Args:
            v: Batch of visible layer state vectors.

        Returns:
            ξ(v): Batch of hidden pre-activation vectors.
        """
        return F.linear(v, self.W, self.h_bias)

    def omega(self, h: torch.Tensor) -> torch.Tensor:
        """Compute the visible pre-activation vector from the hidden units.

        Note the implementation is equivalent to the formulation in the paper, but
        uses batched row vectors instead of individual column vectors.

        **Equations**:
            Mathematical (Paper, Section 3.3):
                ω^(j)T(h) = hᵀW^(j) (j = 1, 2, · · · , nv)

            Implementation:
                ω(h) = hW + b

        **Shapes**:
            Mathematical (Paper):
                h: ``[nh]``
                W^(j): ``[nh, C]``
                ω^(j)T (h): ``[1, C]``

            Implementation:
                h: ``[batch_size, nh]``
                W: ``[nh, nv*C]``
                b: ``[nv*C]``
                ω(h): ``[batch_size, nv*C]``

        Args:
            h: Batch of hidden layer state vectors.

        Returns:
            ω(h): Batch of visible pre-activation vectors.
        """
        return F.linear(h, self.W.t(), self.v_bias)

    def _reshape_visible(self, v: torch.Tensor) -> torch.Tensor:
        """Return visible states as a 2D tensor shaped [batch_size, nv*C]."""
        if v.dim() == 1:
            return v.reshape(1, -1)
        return v.reshape(-1, self.n_visible * self.n_class)

    def bernoulli_sampling(self, p: torch.Tensor) -> torch.Tensor:
        """Sampling from a Bernoulli distribution with prob p."""
        return torch.bernoulli(p)

    def v_to_h(self, v: torch.Tensor, beta_temp: float = 1) -> torch.Tensor:
        """Sample a batch of hidden states from a batch of visible states.

        Computes probabilities using the visible units and then samples
        hidden units from a Bernoulli distribution.

        **Equations**:
            Mathematical (Paper, Section 2.2):
                p_θ(h_i | v) = Bernoulli(σ(ξ_i(v)))  # Eq. (13)

            Implementation:
                p_h = σ(β(ξ(v)))  # element-wise
                h ~ Bernoulli(p_h)  # element-wise

        Notes:
            - ξ(v) is defined in ``xi(...)``.
            - β is defined as 1 / T, not to be confused with beta(...)
            functions defined in other RBM architectures.

        **Shapes**:
            Mathematical (paper):
                v: ``[nv]``
                ξ(v): ``[nh]``
                p_θ(h_i = 1 | v): Scalar

            Implementation:
                Input (v): ``[batch_size, nv*C]``
                ξ(v): ``[batch_size, nh]``
                p_h: ``[batch_size, nh]``
                Output (h): ``[batch_size, nh]``

        Args:
            v: Batch of visible layer state vectors.
            beta_temp: Inverse temperature, 1 / T used when training with
                temperature other than 1.

        Returns:
            h: Batch of hidden layer state vectors.
        """
        p_h = torch.sigmoid(beta_temp * self.xi(v))
        return self.bernoulli_sampling(p_h)

    def h_to_v(self, h: torch.Tensor, beta_temp: float = 1) -> torch.Tensor:
        """Sample a batch of visible states from a batch of hidden states.

        Computes logits using the hidden units and then samples
        visible units from a multinomial distribution.
        Logits = hW + b # [batch_size, nv*C]
        probability p(v|h) = softmax(logits) -> # [batch_size * nv, C]
        Sample from multinomial distribution.

        **Equations**:
            Mathematical (Paper, Section 3.3):
                p_W(j)(v_j | h) = exp(ω_v_j^(j)(h) /
                    sum_{μ=1}^{C} exp(ω_μ^(j)(h))  # Eq. (46)

            Implementation:
                logits = ω(h).view(-1, C)
                p_v = softmax(β * logits, dim=-1)
                samples = multinomial(p_v, num_samples=1)
                v_sample = F.one_hot(samples.squeeze(1), num_classes=C)
                v_sample = v_sample.view(-1, nv*C).float()

        Notes:
            - ω(h) is defined in ``omega(...)``.
            - β is defined as 1 / T, not to be confused with beta(...)
            functions defined in other RBM architectures.

        **Shapes**:
            Mathematical(Paper):
                ω^(j)(h): ``[C, ]``
                ω_v_j^(j)(h): Scalar
                ω_μ^(j)(h): Scalar
                p_W(j)(v_j | h): Scalar

            Implementation:
                Input (h): ``[batch_size, nh]``
                ω(h): ``[batch_size, nv*C]``
                logits: ``[batch_size*nv, C]``
                p_v: ``[batch_size*nv, C]``
                samples: ``[batch_size*nv, 1]``
                v_sample: ``[batch_size*nv, C]``
                Output (v_sample): ``[batch_size, nv*C]``

        Args:
            h: Batch of hidden layer state vectors.
            beta_temp: Inverse temperature, 1 / T used when training with
                temperature other than 1.

        Returns:
            v: Batch of visible layer state vectors.
        """
        logits = self.omega(h) * beta_temp  # [batch_size, nv*C]
        logits = logits.reshape(-1, self.n_class)  # [batch_size*nv, C]
        p_v = F.softmax(logits, dim=-1)  # [batch_size*nv, C]
        samples = torch.multinomial(
            p_v, num_samples=1
        )  # categorical {0,...,C-1}, [batch_size*nv, 1]
        v_sample = F.one_hot(samples.squeeze(1), num_classes=self.n_class)
        v_sample = v_sample.reshape(-1, self.n_visible * self.n_class).float()
        return v_sample

    def langevin_update(
        self, v: torch.Tensor, epsilon: float = 0.1, beta_temp: float = 1
    ) -> torch.Tensor:
        """Perform Langevin dynamics to update the visible units.

        Perform one step of Lagevin dynamics to get new batch of visible units
        from the current, v -> v'.

        **Equations**:
            Mathematical (Paper):
                z ~ N(0, I)  # Gaussian noise vector, Section 2.4.1
                v(n+1) = v(n) - epsilon^2/2 * ∇_vE_θ(v(n)) + epsilon * z  # Section 2.4.1, Eq. (33)
                ∇_vE_θ(v) = -b - Wᵀσ(ξ(v))  # Section 3.2

            Implementation:
                grad_v = -bᵀ - σ(ξ(v)) @ W
                noise = torch.rand_like(v)
                v_new = v - (epsilon**2 / 2.0) * β * grad_v + epsilon * noise.

        Notes:
            - ξ(v) is defined in ``xi(...)``.
            - β is defined as 1 / T, not to be confused with beta(...)
            functions defined in other RBM architectures.

        **Shapes**:
            Mathematical (Paper):
                v(n): ``[nv]``
                ξ(v): ``[nh]``
                W: ``[nh, nv]``
                b: ``[nv]``
                ∇_vE_θ(v): ``[nv]``
                v(n+1): ``[nv]``
                z: ``[nv]``

            Implementation:
                Input (v): ``[batch_size, nv*C]``
                ξ(v): ``[batch_size, nh]``
                W: ``[nh, nv*C]``
                b: ``[nv*C]``
                grad_v: ``[batch_size, nv*C]``
                Output (v_new): ``[batch_size, nv*C]``

        Args:
            v: Batch of visible layer state vectors.
            epsilon: Float used in Langevin dynamics denoting step-size.
            beta_temp: Inverse temperature, 1 / T used when training with
                temperature other than 1.

        Returns:
            v_new: Batch of new visible layer state vectors.
        """
        v = self._reshape_visible(v)

        # if to use auto_diff
        # v = v.detach().clone().requires_grad_(True)
        # E = self.visible_energy(v).sum()
        # grad_v = torch.autograd.grad(E, v)[0] # dE/dv

        # if to calculate gradient dE/dv manually
        grad_v = (
            -self.v_bias.t() - torch.sigmoid(self.xi(v)) @ self.W
        )  # [batch_size, nv*C]

        # Gaussian noise
        noise = torch.randn_like(v)  # [batch_size, nv*C]

        # Langevin update
        v_new = v - (epsilon**2 / 2.0) * beta_temp * grad_v + epsilon * noise

        # absorbing (0,1)
        return v_new.clamp(0, 1).detach()  # torch.sigmoid(v_new).detach()

    def forward(
        self,
        v: torch.Tensor,
        mc: str = "gibbs",
        k: int = 1,
        epsilon: float = 0.1,
        beta_temp: float = 1,
    ) -> torch.Tensor:
        """Performs k-step Gibbs sampling or k-step Langevin dynamics sampling.

        Performs k-step Gibbs sampling where one step computes v->h->v' or
        k-step Langebin dynamics sampling where one step computes v->v'.

        Args:
            v: Batch of visible layer state vectors.
            mc: String indictating the type of sampling, 'gibbs' or 'langevin'.
            k: Number of steps in k-step sampling.
            epsilon: Float used in Langevin dynamics denoting step-size.
            beta_temp: Inverse temperature, 1 / T used when training with
                temperature other than 1.

        Returns:
            v: Batch of new visible layer state vectors after k-step sampling.
        """
        v = self._reshape_visible(v)

        if mc == "gibbs":
            for _ in range(k):
                h = self.v_to_h(v, beta_temp=beta_temp)
                v = self.h_to_v(h, beta_temp=beta_temp)

        elif mc == "langevin":  # Langevin MUST keep autograd to use it
            for _ in range(k):
                v = self.langevin_update(v, epsilon, beta_temp=beta_temp)
            # v = self.bernoulli_sampling(v.detach())

        return v  # .detach()

    def visible_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute the visible energy E(v).

        The visible energy is computed from the visible units.

        **Equations**:
            Mathematical (Paper Section 3.3):
                E_θ(v) = -sum_{i=1}^{nh} Softplus(ξ_i(v))

            Implementation:
                vbias_term = vb
                hidden_term = sum(softplus(ξ(v)), dim=1))
                output = -vbias_term - hidden_term

        Note:
            ξ(v) is defined in ``xi(...)``.

        **Shapes**:
            Mathematical (Paper):
                ξ(v): ``[nh]``
                E_θ(v): Scalar

            Implementation:
                Input (v): ``[batch_size, nv*C]``
                b: ``[nv*C]``
                vbias_term: ``[batch_size]``
                ξ(v): ``[batch_size, nh]``
                hidden_term: ``[batch_size]``
                Output: ``[batch_size]``

        Args:
            v: Batch of visible layer state vectors.

        Returns:
            Batch of visible energies computed from v.
        """
        v = self._reshape_visible(v)
        vbias_term = v @ self.v_bias
        hidden_term = torch.sum(F.softplus(self.xi(v)), dim=1)
        return -vbias_term - hidden_term

    def _initialize_persistent_state(
        self,
        v_batch: torch.Tensor,
        negative_phase_method: str,
        pt_n_chains: int,
        pt_max_T: float,
    ) -> None:
        """Initialize persistent chains used by PCD and PT."""
        self.pt_swap_acceptance = None
        self.pt_swap_attempts = None

        if negative_phase_method == "PCD":
            if (
                self.persistent_v is None
                or self.persistent_v.shape != v_batch.shape
            ):
                self.persistent_v = v_batch.detach().clone()

        elif negative_phase_method == "PT":
            if (
                self.persistent_v_pt is None
                or self.persistent_v_pt.shape[1:] != v_batch.shape
                or self.persistent_v_pt.shape[0] != pt_n_chains
            ):
                self.persistent_v_pt = (
                    v_batch.detach().unsqueeze(0).repeat(pt_n_chains, 1, 1)
                )

            if (
                self.pt_chain_perm is None
                or len(self.pt_chain_perm) != pt_n_chains
            ):
                self._pt_index_history_init(pt_n_chains)

            self._ensure_pt_betas(pt_n_chains, pt_max_T)
            self.pt_swap_attempts = 0
            self.pt_swap_acceptance = 0.0

    def _ensure_pt_betas(
        self, pt_n_chains: int, pt_max_T: float
    ) -> None:
        if (
            self.pt_betas is None
            or self.pt_betas.numel() != pt_n_chains
            or self.pt_betas.device != self.W.device
            or self.pt_max_T != float(pt_max_T)
        ):
            self.pt_betas = self.pt_compute_betas(
                pt_n_chains=pt_n_chains, pt_max_T=pt_max_T
            )
            self.pt_max_T = float(pt_max_T)

    def _sample_negative_phase(
        self,
        v_batch: torch.Tensor,
        negative_phase_method: str,
        mc: str,
        k: int,
        epsilon: float,
        pt_n_chains: int,
        pt_max_T: float,
    ) -> torch.Tensor:
        """Produce the negative-phase visible state for the chosen sampling method."""
        batch_size = v_batch.shape[0]

        with torch.no_grad():
            if negative_phase_method == "CD":
                return self.forward(v_batch, mc, k, epsilon)

            if negative_phase_method == "PCD":
                self.persistent_v = self.persistent_v.detach()
                v_sample = self.forward(self.persistent_v, mc, k, epsilon)
                self.persistent_v = v_sample.detach()
                return v_sample

            if negative_phase_method == "PT":
                self._ensure_pt_betas(pt_n_chains, pt_max_T)
                beta_temps = (
                    self.pt_betas[:, None].repeat(1, batch_size).reshape(-1, 1)
                )
                self.persistent_v_pt = self.persistent_v_pt.detach()
                for _ in range(2):
                    chain_states = self.persistent_v_pt.reshape(
                        -1, self.n_visible * self.n_class
                    )
                    evolved_states = self.forward(
                        chain_states,
                        mc,
                        k,
                        epsilon,
                        beta_temp=beta_temps,
                    ).detach()
                    self.persistent_v_pt.copy_(
                        evolved_states.reshape(self.persistent_v_pt.shape)
                    )
                    swap_accepts = 0
                    for i in range(0, pt_n_chains - 1, 2):
                        if self.pt_metropolis_swap(i, i + 1):
                            swap_accepts += 1
                    self._pt_index_history_append()
                    for i in range(1, pt_n_chains - 1, 2):
                        if self.pt_metropolis_swap(i, i + 1):
                            swap_accepts += 1
                    self._pt_index_history_append()

                    if self.pt_swap_attempts is not None:
                        previous_attempts = self.pt_swap_attempts
                        self.pt_swap_attempts += pt_n_chains - 1
                        if self.pt_swap_attempts:
                            self.pt_swap_acceptance = (
                                self.pt_swap_acceptance * previous_attempts
                                + swap_accepts
                            ) / self.pt_swap_attempts

                return self.persistent_v_pt[0]

            raise ValueError(
                f"Invalid negative_phase_method={negative_phase_method} given."
            )

    @torch.no_grad()
    def train_batch(
        self,
        v0: torch.Tensor,
        negative_phase_method: str = "CD",
        mc: str = "gibbs",
        k: int = 1,
        epsilon: float = 0.1,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
        momentum: float = 0.0,
        pt_n_chains: int = 15,
        pt_max_T: float = 5,
    ) -> dict:
        """Perform gradient descent for one batch with k-step CD, PCD, or PT.

        Performs gradient descent for a batch with either Contrastive
        Divergence (CD), Persistent Contrastive Divergence (PCD), or
        Parallel Tempering (PT) with Maximum likelihood estimation (MLE).

        Relevant Sections from the paper:
            - Section 2.3.1, Maximum likelihood estimation (MLE) and Kullback-Leibler (KL) divergence
            - Section 3.1, Binary (or polar) visible units: Bernoulli (Rademacher) distribution
            - Section 2.4, Selected algorithms for stochastic sampling from the model distribution
            - 2.4.3 Acceleration: parallel tempering

        **Equations**:
            Mathematical (Paper):
                ∇_θL_MLE(θ) = ⟨∇_θE_θ(v)⟩_(v ~ pD) - ⟨∇_θE_θ(v)⟩_(v ~ pθ)  # Section 2.3.1, Eq. (17)
                dE_θ(v)/dW^(j)_iμ = -e_μ^(j)σ(ξ_i)  # Section 3.3, Eq. (47)
                dE_θ(v)/dc_i = -σ(ξ_i(v))  # Section 3.1, Eq. (38)
                dE_θ(v)/db_j = -v_j  # Section 3.1, Eq. (38)

                Swap acceptance probability = min(1, exp((1/T_m - 1/T_m+1)
                    (E_θ(v_(m)) - E_θ(v_(m+1))))  # Section 2.4.3, Eq. (35)

        Note:
            ξ(v) is defined in ``xi(...)``.

        **Shapes**:
            Mathematical (Paper):
                W^(j): ``[nh, C]``
                e: ``[nv*C, 1]``
                e^(j): ``[C]``
                ξ(v): ``[nh]``
                v: ``[nv]``

        Args:
            v0: Visible data batch.
            negative_phase_method: Sampling method for the negative phase, either "CD", "PCD", or "PT".
            mc: String indictating the type of sampling, 'gibbs' or 'langevin'.
            k: Number of steps in k-step sampling.
            epsilon: Float used in Langevin dynamics denoting step-size.
            lr: Learning rate used for gradient updates.
            weight_decay: Weight decay rate for L2 regularization.
            momentum: Momentum coefficient used for trianing with momentum.
            pt_n_chains: Number of chains used for Parallel Tempering (PT) sampling.
            pt_max_T: Maximum temperature used for Parallel Tempering (PT) sampling.

        Returns:
            dict: Training metrics and diagnostics.
                - E_data: Visible energy of data.
                - E_model: Visible energy of the model samples.
                - E_diff: Difference between E_data and E_model.
                - PL: negative-pseudo-log-likelihood.
                - loss: Reconstruction cross entropy.
        """
        v_batch = self._reshape_visible(v0)
        p_h_batch = torch.sigmoid(self.xi(v_batch))  # [batch_size, nh]

        self._initialize_persistent_state(
            v_batch, negative_phase_method, pt_n_chains, pt_max_T
        )

        # data term
        self.W.grad = -torch.matmul(p_h_batch.t(), v_batch) / v_batch.size(
            0
        )  # [nh, nv]
        self.v_bias.grad = -torch.mean(v_batch, dim=0)  # [nv]
        self.h_bias.grad = -torch.mean(p_h_batch, dim=0)  # [nh]

        v_sample = self._sample_negative_phase(
            v_batch,
            negative_phase_method,
            mc,
            k,
            epsilon,
            pt_n_chains,
            pt_max_T,
        )

        p_h_sample = torch.sigmoid(self.xi(v_sample))  # [batch_size, nh]

        # data term - model term
        self.W.grad -= -torch.matmul(p_h_sample.t(), v_sample) / v_sample.size(
            0
        )  # [nh, nv]
        self.v_bias.grad -= -torch.mean(v_sample, dim=0)  # [nv]
        self.h_bias.grad -= -torch.mean(p_h_sample, dim=0)  # [nh]

        if weight_decay != 0:
            # Weight Decay: L2 Regularization
            self.W.grad += weight_decay * self.W

        if momentum != 0:
            # Calculate momentum, or delta W
            with torch.no_grad():
                self.vW.mul_(momentum).add_(self.W.grad, alpha=lr)
                self.vv_bias.mul_(momentum).add_(self.v_bias.grad, alpha=lr)
                self.vh_bias.mul_(momentum).add_(self.h_bias.grad, alpha=lr)

            # Update parameters manually by gradient descent
            with torch.no_grad():
                self.W -= self.vW
                self.v_bias -= self.vv_bias
                self.h_bias -= self.vh_bias
        else:
            with torch.no_grad():
                self.W -= lr * self.W.grad
                self.v_bias -= lr * self.v_bias.grad
                self.h_bias -= lr * self.h_bias.grad

        # self.W.data.clamp_(-3, 5)

        with torch.inference_mode():
            E_data = self.visible_energy(v_batch).mean()
            E_model = self.visible_energy(v_sample).mean()
            E_diff = E_model - E_data

            PL = self.compute_pseudo_likelihood(v_batch)

            # loss = nn.MSELoss(reduction='mean')
            # MSE = loss(v_sample, v_batch)
            # v_recon = self.forward(v_batch, mc='gibbs', k=1)
            # MSE = torch.mean((v_recon - v_batch)**2)

            logits = self.omega(self.v_to_h(v_batch))  # [batch_size, nv*C]
            CE_reconstruction_loss = F.cross_entropy(
                logits.reshape(-1, self.n_class),
                v_batch.reshape(-1, self.n_class),
            )
            hidden_mean = p_h_sample.mean().detach().cpu().item()
            visible_occupancy = (
                v_batch.reshape(-1, self.n_class)
                .mean(dim=0)
                .detach()
                .cpu()
                .tolist()
            )
            grad_norms = {
                "W": float(self.W.grad.norm().detach().cpu()),
                "v_bias": float(self.v_bias.grad.norm().detach().cpu()),
                "h_bias": float(self.h_bias.grad.norm().detach().cpu()),
            }

        return {
            "E_data": E_data.item(),
            "E_model": E_model.item(),
            "E_diff": E_diff.item(),
            "PL": PL.detach().item(),
            "CE_recon_loss": CE_reconstruction_loss.item(),
            "hidden_mean": hidden_mean,
            "visible_occupancy": visible_occupancy,
            "pt_swap_acceptance": float(self.pt_swap_acceptance)
                if self.pt_swap_acceptance is not None
                else None,
            "grad_norms": grad_norms,
        }

    @torch.no_grad()
    def compute_pseudo_likelihood(self, v: torch.Tensor) -> torch.Tensor:
        """Estimate the batch negative pseudo-log-likelihood using one site per sample."""
        v_batch = self._reshape_visible(v)
        batch_size = v_batch.size(0)
        category_states = torch.eye(
            self.n_class, device=v_batch.device, dtype=v_batch.dtype
        )
        sites = torch.tensor(
            [random.randrange(self.n_visible) for _ in range(batch_size)],
            device=v_batch.device,
        )
        candidates = (
            v_batch.reshape(batch_size, self.n_visible, self.n_class)
            .unsqueeze(1)
            .expand(-1, self.n_class, -1, -1)
            .clone()
        )
        batch_indices = torch.arange(batch_size, device=v_batch.device)[:, None]
        category_indices = torch.arange(self.n_class, device=v_batch.device)[
            None, :
        ]
        candidates[
            batch_indices, category_indices, sites[:, None], :
        ] = category_states

        candidate_energies = self.visible_energy(
            candidates.reshape(batch_size * self.n_class, -1)
        ).reshape(batch_size, self.n_class)
        observed_energies = self.visible_energy(v_batch)
        log_conditionals = -observed_energies - torch.logsumexp(
            -candidate_energies, dim=1
        )

        return -self.n_visible * log_conditionals.mean()

    def pt_compute_betas(
        self,
        pt_n_chains=15,
        pt_max_T=5,
    ) -> list:
        """Compute the inverse temperatures (betas) for Parallel Tempering (PT).

        Args:
            pt_n_chains: Number of chains used for Parallel Tempering (PT) sampling.
            pt_max_T: Maximum temperature used for Parallel Tempering (PT) sampling.

        Returns:
            list: A list of inverse temperatures (betas) for each chain.
        """
        temps = torch.tensor(
            np.geomspace(1.0, pt_max_T, pt_n_chains),
            dtype=self.W.dtype,
            device=self.W.device,
        )
        betas = 1.0 / temps
        return betas

    def _pt_index_history_init(self, pt_n_chains: int):
        """Initialize the index history for Parallel Tempering (PT)."""
        self.pt_chain_perm = list(range(pt_n_chains))
        self.pt_index_history = {str(i): [] for i in range(pt_n_chains)}
        self._pt_index_history_append()

    def _pt_index_history_append(self):
        """Append the current chain permutation to the index history."""
        if self.pt_index_history is None or self.pt_chain_perm is None:
            return
        for position, original_id in enumerate(self.pt_chain_perm):
            self.pt_index_history[str(original_id)].append(position)

    def _visible_log_unnormalized(
        self, v: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        """Compute the log unnormalized marginal probability of visible states."""
        v = self._reshape_visible(v)
        return beta * (v @ self.v_bias) + F.softplus(
            beta * self.xi(v)
        ).sum(dim=1)

    def _pt_log_swap_ratio(self, idx1: int, idx2: int) -> torch.Tensor:
        """Compute the log acceptance ratio for swapping two batched PT replicas."""
        v1 = self.persistent_v_pt[idx1]
        v2 = self.persistent_v_pt[idx2]
        beta1 = self.pt_betas[idx1]
        beta2 = self.pt_betas[idx2]
        log_ratio_per_sample = (
            self._visible_log_unnormalized(v2, beta1)
            + self._visible_log_unnormalized(v1, beta2)
            - self._visible_log_unnormalized(v1, beta1)
            - self._visible_log_unnormalized(v2, beta2)
        )
        return log_ratio_per_sample.sum()

    def pt_metropolis_swap(self, idx1: int, idx2: int) -> bool:
        """Perform a Metropolis swap between two chains in Parallel Tempering (PT).

        Args:
            idx1: Index of the first chain.
            idx2: Index of the second chain.

        Returns:
            bool: True if the swap was accepted, False otherwise.
        """
        log_ratio = self._pt_log_swap_ratio(idx1, idx2)
        acceptance_probability = torch.exp(torch.clamp(log_ratio, max=0))

        if torch.rand((), device=log_ratio.device) < acceptance_probability:
            tmp = self.persistent_v_pt[idx1].clone()
            self.persistent_v_pt[idx1].copy_(self.persistent_v_pt[idx2])
            self.persistent_v_pt[idx2].copy_(tmp)

            if self.pt_chain_perm is not None:
                self.pt_chain_perm[idx1], self.pt_chain_perm[idx2] = (
                    self.pt_chain_perm[idx2],
                    self.pt_chain_perm[idx1],
                )

            return True

        return False
