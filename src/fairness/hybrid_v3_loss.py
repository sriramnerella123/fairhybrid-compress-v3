from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FairHybridV3Loss(nn.Module):
    def __init__(
        self,
        train_group_counts: list[int],
        alpha_kd: float = 0.40,
        t_min: float = 1.0,
        t_max: float = 3.0,
        margin_scale: float = 1.5,
        boundary_gamma: float = 0.0,
        dro_lr: float = 0.03,
        ema_beta: float = 0.85,
        loss_shrink_tau: float = 100.0,
        size_adj_c: float = 1.0,
        q_min: float = 0.02,
        q_max: float = 0.50,
        use_dro: bool = True,
        use_adaptive_t: bool = True,
        eps_eodd: float = 0.17,
        eps_eopp: float = 0.17,
        z_safe: float = 1.64,
        dual_lr_init: float = 0.05,
        dual_max: float = 15.0,
        dual_warmup_epochs: int = 2,
        min_batch_cell: int = 4,
    ) -> None:
        super().__init__()
        self.num_groups = len(train_group_counts)
        self.alpha_kd = alpha_kd
        self.t_min = t_min
        self.t_max = t_max
        self.margin_scale = margin_scale
        self.boundary_gamma = boundary_gamma
        self.dro_lr = dro_lr
        self.ema_beta = ema_beta
        self.loss_shrink_tau = loss_shrink_tau
        self.q_min = q_min
        self.q_max = q_max
        self.use_dro = use_dro
        self.use_adaptive_t = use_adaptive_t
        self.eps_eodd = eps_eodd
        self.eps_eopp = eps_eopp
        self.z_safe = z_safe
        self.dual_lr_init = dual_lr_init
        self.dual_max = dual_max
        self.dual_warmup_epochs = dual_warmup_epochs
        self.min_batch_cell = min_batch_cell

        counts = torch.tensor(train_group_counts, dtype=torch.float32).clamp_min(1.0)
        self.register_buffer("train_counts", counts)
        self.register_buffer("size_adj", size_adj_c / torch.sqrt(counts))
        self.register_buffer("q", torch.full((self.num_groups,), 1.0 / self.num_groups))
        self.register_buffer("ema_loss", torch.zeros(self.num_groups))
        self.register_buffer("ema_init", torch.zeros(self.num_groups, dtype=torch.bool))
        self.register_buffer("lambda_eodd", torch.tensor(0.0))
        self.register_buffer("lambda_eopp", torch.tensor(0.0))
        self.register_buffer("target_eodd", torch.tensor(float(eps_eodd)))
        self.register_buffer("target_eopp", torch.tensor(float(eps_eopp)))
        self.se_frozen = False

    def _project_bounded_simplex(self, q: torch.Tensor) -> torch.Tensor:
        q = q / q.sum().clamp_min(1e-12)
        for _ in range(5):
            q = q.clamp(min=self.q_min, max=self.q_max)
            q = q / q.sum().clamp_min(1e-12)
        return q

    def _smooth_gaps(self, probs_pos: torch.Tensor, y: torch.Tensor, g: torch.Tensor):
        device = probs_pos.device
        pos_m, neg_m = [], []
        for grp in range(self.num_groups):
            m1 = (y == 1) & (g == grp)
            m0 = (y == 0) & (g == grp)
            if int(m1.sum().item()) >= self.min_batch_cell:
                pos_m.append(probs_pos[m1].mean())
            if int(m0.sum().item()) >= self.min_batch_cell:
                neg_m.append(probs_pos[m0].mean())
        tpr_gap = (
            torch.stack(pos_m).max() - torch.stack(pos_m).min()
            if len(pos_m) >= 2
            else torch.tensor(0.0, device=device)
        )
        fpr_gap = (
            torch.stack(neg_m).max() - torch.stack(neg_m).min()
            if len(neg_m) >= 2
            else torch.tensor(0.0, device=device)
        )
        return torch.maximum(tpr_gap, fpr_gap), tpr_gap

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_oof_logits: torch.Tensor,
        targets: torch.Tensor,
        groups: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        s_l = student_logits.view(-1)
        t_l = teacher_oof_logits.view(-1).detach()
        y_f = targets.float().view(-1)
        y_l = y_f.long()

        with torch.no_grad():
            correct = ((t_l >= 0.0).long() == y_l).float()
            margin = t_l.abs()
            if self.use_adaptive_t:
                conf = torch.clamp(margin / self.margin_scale, 0.0, 1.0)
                T_i = self.t_min + (self.t_max - self.t_min) * conf
            else:
                T_i = torch.full_like(margin, 2.0)
            w_i = (
                1.0 + self.boundary_gamma * correct * torch.exp(-margin / self.margin_scale)
                if self.boundary_gamma > 0.0
                else torch.ones_like(margin)
            )

        ce_i = F.binary_cross_entropy_with_logits(s_l, y_f, reduction="none")
        p_t = torch.sigmoid(t_l / T_i)
        kl_i = (
            p_t * (torch.log(p_t.clamp_min(1e-7)) - F.logsigmoid(s_l / T_i))
            + (1.0 - p_t) * (torch.log((1.0 - p_t).clamp_min(1e-7)) - F.logsigmoid(-s_l / T_i))
        ) * (T_i ** 2)

        sample_loss = w_i * ((1.0 - self.alpha_kd * correct) * ce_i + (self.alpha_kd * correct) * kl_i)

        if self.use_dro:
            g_losses, active_g = [], []
            for grp in range(self.num_groups):
                m = groups == grp
                if int(m.sum().item()) >= 2:
                    g_losses.append(sample_loss[m].mean())
                    active_g.append(grp)
            if g_losses:
                l_vec = torch.stack(g_losses)
                idx = torch.tensor(active_g, device=self.q.device, dtype=torch.long)
                with torch.no_grad():
                    for pos, grp in enumerate(active_g):
                        lv = l_vec[pos].detach().clamp(max=10.0)
                        if not self.ema_init[grp]:
                            self.ema_loss[grp] = lv
                            self.ema_init[grp] = True
                        else:
                            self.ema_loss[grp] = self.ema_beta * self.ema_loss[grp] + (1.0 - self.ema_beta) * lv
                    macro_ema = self.ema_loss[idx].mean()
                    w_s = self.train_counts[idx] / (self.train_counts[idx] + self.loss_shrink_tau)
                    shrunk = w_s * self.ema_loss[idx] + (1.0 - w_s) * macro_ema
                    risk = shrunk + self.size_adj[idx]
                    q_next = self.q.clone()
                    q_next[idx] = q_next[idx] * torch.exp(self.dro_lr * (risk - risk.mean()))
                    self.q.copy_(self._project_bounded_simplex(q_next))
                task_loss = (self.q[idx] * l_vec).sum() / self.q[idx].sum().clamp_min(1e-12)
            else:
                task_loss = sample_loss.mean()
        else:
            task_loss = sample_loss.mean()

        eodd_s, eopp_s = self._smooth_gaps(torch.sigmoid(s_l), y_l, groups)
        fair_pen = (
            self.lambda_eodd * F.relu(eodd_s - self.target_eodd)
            + self.lambda_eopp * F.relu(eopp_s - self.target_eopp)
        )
        total = task_loss + fair_pen
        return total, {
            "total": float(total.detach()),
            "task": float(task_loss.detach()),
            "eodd_s": float(eodd_s.detach()),
            "eopp_s": float(eopp_s.detach()),
            "lambda_eodd": float(self.lambda_eodd),
            "lambda_eopp": float(self.lambda_eopp),
        }

    @torch.no_grad()
    def freeze_dual_targets(self, cal_eodd_se: float, cal_eopp_se: float):
        floor_eodd = max(0.02, 0.50 * self.eps_eodd)
        floor_eopp = max(0.02, 0.50 * self.eps_eopp)
        self.target_eodd.fill_(max(floor_eodd, self.eps_eodd - self.z_safe * cal_eodd_se))
        self.target_eopp.fill_(max(floor_eopp, self.eps_eopp - self.z_safe * cal_eopp_se))
        self.se_frozen = True

    @torch.no_grad()
    def dual_step(self, cal_eodd: float, cal_eopp: float, cal_eodd_se: float, cal_eopp_se: float, epoch: int):
        if epoch < self.dual_warmup_epochs:
            return
        if not self.se_frozen:
            self.freeze_dual_targets(cal_eodd_se, cal_eopp_se)
        step = self.dual_lr_init / math.sqrt(1.0 + max(0, epoch - self.dual_warmup_epochs))
        self.lambda_eodd.copy_(
            torch.clamp(self.lambda_eodd + step * (cal_eodd - float(self.target_eodd)), 0.0, self.dual_max)
        )
        self.lambda_eopp.copy_(
            torch.clamp(self.lambda_eopp + step * (cal_eopp - float(self.target_eopp)), 0.0, self.dual_max)
        )