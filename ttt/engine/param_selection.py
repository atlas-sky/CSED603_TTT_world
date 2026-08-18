"""AdaptSpec -> 실제 파라미터 목록. 모델 구조를 모르는 채로 이름 패턴으로만 고른다."""

from __future__ import annotations

import fnmatch
import re
from typing import Sequence

import torch.nn as nn

from ttt.adapters.base import AdaptSpec

# LayerNorm / RMSNorm / GroupNorm 계열을 이름으로 잡는다.
# 세 레포 모두 norm 모듈 이름이 다르므로 패턴을 넉넉히 둔다.
_NORM_PATTERNS = ("*norm*", "*ln_*", "*_ln", "*layernorm*", "*rmsnorm*")
_LORA_PATTERNS = ("*lora_*", "*.lora.*")


def select_parameters(module: nn.Module, spec: AdaptSpec) -> list[nn.Parameter]:
    named = list(module.named_parameters())

    if spec.scope == "full":
        chosen = named
    elif spec.scope == "norm":
        chosen = [(n, p) for n, p in named if _match_any(n, _NORM_PATTERNS)]
    elif spec.scope == "lora":
        chosen = [(n, p) for n, p in named if _match_any(n, _LORA_PATTERNS)]
    elif spec.scope == "action_head":
        chosen = [(n, p) for n, p in named if "action_model" in n or "action_head" in n]
    elif spec.scope == "backbone_last_n":
        chosen = _last_n_blocks(named, spec.backbone_last_n)
    else:
        raise ValueError(f"unknown scope: {spec.scope}")

    if spec.include_patterns:
        chosen += [(n, p) for n, p in named if _match_any(n, spec.include_patterns)]
    if spec.exclude_patterns:
        chosen = [(n, p) for n, p in chosen if not _match_any(n, spec.exclude_patterns)]

    # 중복 제거(패턴이 겹칠 수 있다). id 기준.
    seen, out = set(), []
    for _, p in chosen:
        if id(p) not in seen:
            seen.add(id(p))
            out.append(p)

    if not out:
        raise RuntimeError(
            f"scope={spec.scope!r} 로 고른 파라미터가 0개다. "
            "모델의 named_parameters() 를 찍어보고 include_patterns 를 직접 지정할 것."
        )

    # 적응 대상만 grad on. 나머지는 전부 off (메모리 + 안전).
    for p in module.parameters():
        p.requires_grad_(False)
    for p in out:
        p.requires_grad_(True)
    return out


def _match_any(name: str, patterns: Sequence[str]) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in patterns)


def _last_n_blocks(named, n: int):
    """`...layers.<idx>....` 형태에서 뒤쪽 n 개 블록만 고른다."""
    if n <= 0:
        return []
    idx_re = re.compile(r"\.(?:layers|blocks|h)\.(\d+)\.")
    indices = {int(m.group(1)) for nm, _ in named if (m := idx_re.search(nm))}
    if not indices:
        return []
    keep = set(sorted(indices)[-n:])
    return [(nm, p) for nm, p in named if (m := idx_re.search(nm)) and int(m.group(1)) in keep]
