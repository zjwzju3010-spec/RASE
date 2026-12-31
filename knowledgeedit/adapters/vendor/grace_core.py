"""GRACE (Hartvigsen et al., NeurIPS 2023) — Qwen2-7B port for the KE harness.

Parameter-preserving editing: a GRACEAdapter wraps one MLP module
(configured via rewrite_module_tmp × layers[0]; MedEditBench reference = layer
31 down_proj). The codebook stores (key = module input at the last prompt
token, value = trainable output vector, eps = per-entry radius). Hit =>
hard-replace the module output at the query position (closest key wins);
miss => identity. No base weights change.

Port decisions (documented deviations):
  - Query/output position = last prompt token of the CURRENT scored sequence.
    score_targets exposes each row's prompt/target boundary through
    utils.edit_hooks.prompt_spans; the adapter reads it there. Official GRACE
    evaluates generatively (last input token = last prompt token); our NLL
    protocol needs the explicit boundary.
  - Value trained in fp32 master (fp16 write NaN precedent: RevokeThenFT),
    cast to model dtype at use.
  - Entry maintenance follows official Algorithm 1: add / split (label
    differs, both eps shrink to d_min/2) / expand (same label, eps := d_min
    "coverage"). Label = target_new string.
  - Fresh Adam per edit on the chosen entry's value only; base model params
    frozen (activation gradients still flow to the value).
  - The outer KnowledgeEdit adapter owns codebook serialization and reset,
    supporting sequential resume and independent single-case edits.
"""
from typing import Any, Dict, List, Tuple

import torch
from torch import nn

from typing import Any as GraceHyperParams
from knowledgeedit.adapters import prompt_scope as edit_hooks


class GRACEAdapter(nn.Module):
    def __init__(self, inner: nn.Module, hparams: GraceHyperParams):
        super().__init__()
        self.inner = inner
        self.hparams = hparams
        self.keys = []            # list of (in_features,) fp32 tensors, on device
        self.values = nn.ParameterList()  # (out_features,) fp32 masters
        self.eps = []             # per-entry radius
        self.labels = []          # target_new fingerprint
        self._capture = None      # dict to capture (key, warm value) during edit

    # -- codebook maintenance (official Algorithm 1) -----------------------
    def plan_entry(self, key: torch.Tensor, label: str):
        """Decide add/split/expand; return index of the entry to train."""
        if not self.keys:
            self.keys.append(key.detach().float())
            self.values.append(nn.Parameter(torch.randn(
                self.inner.weight.shape[0], device=key.device)))  # (out_features,) fp32
            self.eps.append(self.hparams.eps_init)
            self.labels.append(label)
            return len(self.keys) - 1
        keys = torch.stack(self.keys)
        d = torch.norm(keys - key.detach().float(), dim=1)
        d_min, i_min = d.min(dim=0)
        d_min, i_min = d_min.item(), i_min.item()
        if d_min > self.eps[i_min]:  # official Alg.1: beyond closest entry's radius
            self.keys.append(key.detach().float())
            self.values.append(nn.Parameter(torch.randn(
                self.inner.weight.shape[0], device=key.device)))  # (out_features,) fp32
            self.eps.append(self.hparams.eps_init)
            self.labels.append(label)
            return len(self.keys) - 1
        if self.labels[i_min] != label:
            self.eps[i_min] = d_min / 2
            self.keys.append(key.detach().float())
            self.values.append(nn.Parameter(torch.randn(
                self.inner.weight.shape[0], device=key.device)))  # (out_features,) fp32
            self.eps.append(d_min / 2 - 1e-5)
            self.labels.append(label)
            return len(self.keys) - 1
        self.eps[i_min] = d_min  # expand ("coverage")
        return i_min

    # -- forward ------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        spans = edit_hooks.get_spans()
        if self._capture is not None:
            # edit-time capture: key + identity-start value at the query position
            # (runs even when the codebook is empty — that is the first-entry case)
            if spans is not None and len(spans) == x.shape[0]:
                b, device = x.shape[0], x.device
                q_pos = torch.tensor([p - 1 for p, _ in spans], device=device)
                q = x[torch.arange(b, device=device), q_pos].float()
                self._capture["key"] = q[0].detach()
                self._capture["warm"] = out[0, int(q_pos[0])].detach().float()
            return out
        if not self.keys or spans is None or len(spans) != x.shape[0]:
            return out
        b, device = x.shape[0], x.device
        q_pos = torch.tensor([p - 1 for p, _ in spans], device=device)
        q = x[torch.arange(b, device=device), q_pos].float()
        keys = torch.stack(self.keys).to(device)
        dist = torch.norm(q.unsqueeze(1) - keys.unsqueeze(0), dim=2)  # (B, N)
        best_d, best_i = dist.min(dim=1)
        eps_best = torch.tensor(self.eps, device=device)[best_i]
        hit = best_d <= eps_best
        if not hit.any():
            return out
        self.forward_hits = getattr(self, 'forward_hits', 0) + int(hit.sum())
        delta = torch.zeros_like(out)
        for i in hit.nonzero(as_tuple=True)[0].tolist():
            value = self.values[int(best_i[i])].to(out.dtype)
            pos = int(q_pos[i])
            delta[i, pos] = value - out[i, pos].detach()
        return out + delta


def _wrap_once(model, hparams: GraceHyperParams) -> GRACEAdapter:
    module_path = hparams.rewrite_module_tmp.format(hparams.layers[0])
    parent_path, _, attr = module_path.rpartition(".")
    parent = model.get_submodule(parent_path)
    existing = getattr(parent, attr)
    if isinstance(existing, GRACEAdapter):
        return existing
    adapter = GRACEAdapter(existing, hparams)
    setattr(parent, attr, adapter)
    return adapter

