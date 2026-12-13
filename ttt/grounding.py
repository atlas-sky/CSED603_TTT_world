"""Instruction-guided layer selection (interim report §5.2) 의 grounding 부분.

  1. 지시문 -> 대상 물체(와 목적지) 구절           parse_targets()
  2. 실행 뒤 관측에서 그 구절의 박스                 Grounder.detect()
  3. 박스 -> DINOv3 토큰 (cls + reg 4 + 14x14 patch) regions_to_tokens()
  4. 영역별로 토큰을 update / evaluation 으로 나눔   split_tokens()

RoboCasa-GR1 의 지시문 템플릿은 셋뿐이다 (benchmarks/robocasa-gr1-tabletop-tasks/.../tabletop_*_pnp.py):
  "pick up the {obj}, place it into the {microwave|cabinet|drawer} and close the ..."
  "pick the {obj} from the {src} and place it in|on the {dst}"
  "pick the {obj} from the {src} and place it on the level #n of the the {dst}"
보고서대로 대상 물체와 목적지만 쓴다 (출발지는 쓰지 않는다).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import torch

# DINOv3 ViT-S/16, 224 px: last_hidden_state = [cls, register x4, patch 14x14 (row-major)]
N_GLOBAL = 5
GRID = 14
PATCH = 16
N_TOKENS = N_GLOBAL + GRID * GRID

_PATTERNS = [
    re.compile(r"pick up the (?P<obj>.+?), place it into the (?P<dst>.+?) and close"),
    re.compile(r"pick the (?P<obj>.+?) from the .+? and place it on the level #\d+ of the (?:the )?(?P<dst>.+?)$"),
    re.compile(r"pick the (?P<obj>.+?) from the .+? and place it (?:in|on|into) the (?P<dst>.+?)$"),
    re.compile(r"put the (?P<obj>.+?) into the (?P<dst>.+?)$"),
]


def parse_targets(instruction: str) -> list[str]:
    """지시문 -> [대상 물체, 목적지]. 템플릿에 안 맞으면 빈 목록 (그 청크는 갱신을 건너뛴다)."""
    s = instruction.strip().lower().rstrip(".")
    for p in _PATTERNS:
        m = p.search(s)
        if m:
            out = [m.group("obj").strip(), m.group("dst").strip()]
            return [x for i, x in enumerate(out) if x and x not in out[:i]]
    return []


@dataclass
class Box:
    phrase: str
    xyxy: tuple[float, float, float, float]   # 입력 이미지 픽셀 좌표
    score: float


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# 지시문 물체명 -> 검출 질의 구절. RoboCasa 의 우유는 종이팩이라 "milk" 만으로는 Grounding DINO 점수가 낮다
# (중앙값 0.13 vs "milk carton" 0.43, 카메라 이동 PnPMilkToMicrowaveClose 46 프레임).
ALIASES = {"milk": "milk carton"}


class Grounder:
    """frozen Grounding DINO (HF transformers). 구절마다 점수가 가장 높은 박스 하나."""

    def __init__(self, path: str, device: str = "cuda", box_threshold: float = 0.20, text_threshold: float = 0.20,
                 upscale: int = 448):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self.box_t, self.text_t, self.upscale = device, box_threshold, text_threshold, upscale

    @torch.no_grad()
    def _run(self, image: np.ndarray, phrases: list[str]):
        import cv2

        h, w = image.shape[:2]
        img = cv2.resize(image, (self.upscale, self.upscale), interpolation=cv2.INTER_CUBIC) if self.upscale else image
        text = ". ".join(phrases) + "."
        inputs = self.proc(images=img, text=text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.box_t, text_threshold=self.text_t,
            target_sizes=[(h, w)])[0]   # 원래 이미지 좌표로 돌려받는다
        labels = res.get("text_labels", res.get("labels"))
        return [(str(l), tuple(float(v) for v in b), float(s))
                for l, b, s in zip(labels, res["boxes"].tolist(), res["scores"].tolist())]

    def detect(self, image: np.ndarray, phrases: list[str]) -> list[Box]:
        """구절마다 따로 질의해 최고 점수 박스 하나. 못 찾은 구절은 빠진다.

        한 번에 "milk. microwave." 로 질의하면 Grounding DINO 가 라벨을 "milk microwave" 처럼 합쳐 내놓아
        같은 박스가 두 구절에 붙는다 (2026-12-12 확인). 그래서 구절별로 따로 돌린다.
        검출용 구절은 ALIASES 로 바꿀 수 있다 (지시문의 물체명이 검출기에 약한 경우, 예: milk -> milk carton).
        """
        out = []
        for ph in phrases:
            dets = self._run(image, [ALIASES.get(ph, ph)])
            if dets:
                _, b, sc = max(dets, key=lambda d: d[2])
                out.append(Box(ph, b, sc))
        return out

    def distractors(self, image: np.ndarray, targets: list[Box], n: int, prompt: str = "object",
                    max_iou: float = 0.1) -> list[Box]:
        """대조군: 지시문과 무관한, 화면에 보이는 다른 물체 n 개 (대상 박스와 거의 안 겹치는 것, 점수순).

        보고서 §5.2 "grounding 모델에 다른 보이는 물체를 가리키는 틀린 지시문" 을 장면과 무관하게 만들 수 있도록
        일반 구절로 검출한 뒤 대상과 겹치지 않는 박스를 고른다.
        """
        dets = sorted(self._run(image, [prompt]), key=lambda d: -d[2])
        out: list[Box] = []
        for lab, b, s in dets:
            if all(iou(b, t.xyxy) <= max_iou for t in targets) and all(iou(b, o.xyxy) <= 0.5 for o in out):
                out.append(Box(f"distractor:{lab}", b, s))
            if len(out) == n:
                break
        return out


def box_tokens(xyxy, image_size: int = 224) -> np.ndarray:
    """박스와 겹치는 patch 토큰 번호 (N_GLOBAL 오프셋 포함). patch 중심이 박스 안에 있는 것,
    하나도 없으면(작은 박스) 박스 중심이 든 patch 하나."""
    s = image_size / GRID
    x0, y0, x1, y1 = xyxy
    c = (np.arange(GRID) + 0.5) * s
    cols = np.where((c >= x0) & (c <= x1))[0]
    rows = np.where((c >= y0) & (c <= y1))[0]
    if len(cols) == 0 or len(rows) == 0:
        r = int(np.clip((y0 + y1) / 2 // s, 0, GRID - 1))
        q = int(np.clip((x0 + x1) / 2 // s, 0, GRID - 1))
        return np.array([N_GLOBAL + r * GRID + q])
    return np.array([N_GLOBAL + r * GRID + q for r in rows for q in cols])


@dataclass
class TokenSplit:
    eval_sets: list[np.ndarray]          # 영역별 evaluation 토큰 V_r
    update_mask: np.ndarray              # (N_TOKENS,) bool, 갱신 loss 에 쓰는 토큰
    regions: list[Box] = field(default_factory=list)
    skipped: str | None = None           # 건너뛴 이유 (None 이면 유효)

    @property
    def n_eval(self) -> int:
        return int(sum(len(v) for v in self.eval_sets))


def split_tokens(regions: list[Box], rng: np.random.Generator, eval_frac: float = 0.5, min_eval: int = 2,
                 image_size: int = 224) -> TokenSplit:
    """영역마다 토큰을 섞어 eval_frac 만큼 evaluation, 나머지는 update 로. evaluation 토큰은 어느 영역의 것이든
    갱신 loss 에서 뺀다. evaluation 토큰이 min_eval 개 미만인 영역은 버리고, 남는 영역이 없으면 skipped."""
    update = np.ones(N_TOKENS, dtype=bool)
    eval_sets, kept = [], []
    for b in regions:
        toks = rng.permutation(box_tokens(b.xyxy, image_size))
        n_ev = int(np.ceil(eval_frac * len(toks)))
        if n_ev < min_eval or n_ev >= len(toks):   # 갱신용이 하나도 안 남는 작은 영역도 버린다
            continue
        eval_sets.append(np.sort(toks[:n_ev]))
        kept.append(b)
    for v in eval_sets:
        update[v] = False
    skipped = None if eval_sets else ("no_region" if not regions else "few_eval_tokens")
    return TokenSplit(eval_sets, update, kept, skipped)


def uniform_split(n_eval: int, rng: np.random.Generator) -> TokenSplit:
    """대조군: 같은 개수의 evaluation 토큰을 patch 전체에서 고르게 뽑는다 (지시문 정보 없이 후보 탐색만)."""
    toks = np.sort(rng.choice(np.arange(N_GLOBAL, N_TOKENS), size=n_eval, replace=False))
    update = np.ones(N_TOKENS, dtype=bool)
    update[toks] = False
    return TokenSplit([toks], update, [Box("uniform", (0, 0, 224, 224), 1.0)])
