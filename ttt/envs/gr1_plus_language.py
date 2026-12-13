"""GR1-Plus 언어 섭동: LIBERO-Plus 의 지시문 재작성 유형을 RoboCasa-GR1 지시문에 옮긴다.

LIBERO-Plus 는 LLM 으로 지시문을 다시 썼다(bddl 의 :language 만 바뀐 1,537 변형).
실측해 보면 재작성은 네 유형이다:
  (a) 대화형/공손한 틀  "Id appreciate it if you could turn on the stove right away"
  (b) 동사·구문 바꿔쓰기 "nudge the dish toward the front of the cooker"
  (c) 무관한 맥락 추가   "The children need their milk  pick it up ..."
  (d) 상식 기반 재지칭   "activate the appliance used for cooking"  (명사 -> 기능 설명)
GR1 의 지시문은 템플릿 두 개뿐이고(24 태스크 실측, experiments/probe_gr1_plus_hooks.py)
Novel 18 태스크는 물체가 에피소드마다 바뀌므로, 문장 전체가 아니라 템플릿과 어휘집을
작성해 두고 실행 중에 채운다. 아래 문구는 LLM 으로 위 네 유형을
따라 작성했다 (2026-10-17). LLM 출력이므로 이 파일 자체가 원본이다 — 고치면 벤치마크가 바뀐다.

수준 L 은 '과제 단어가 얼마나 남아 있는가' 로 정했다:
  L1 (a) 틀만 씌움       — 원문이 그대로 들어 있다
  L2 (b) 동사·구문 바꿈   — 명사는 그대로
  L3 (c) 맥락 문장 추가   — 원문 그대로 + 무관한 문장
  L4 (d) 용기/가구 재지칭 — 물체 명사는 그대로
  L5 (b)+(d) 물체까지 재지칭 + 구문 바꿈
문자 제약: GrootRoboCasaEnv 의 ALLOWED_LANGUAGE_CHARSET (하이픈·따옴표 없음), 256자 이하.
"""

from __future__ import annotations

import re

# 원래 지시문 템플릿 (robocasa 실측)
RE_DC = re.compile(r"^pick up the (?P<obj>.+?), place it into the (?P<fix>.+?) and close the (?P=fix)$")
RE_PNP = re.compile(r"^pick the (?P<obj>.+?) from the (?P<src>.+?) and place it in the (?P<dst>.+)$")

# (d) 상식 기반 재지칭. 원문 명사 -> 기능 설명 2개.
DESCRIBE = {
    # 물체 (DC 6종 + Novel 10종)
    "cup": ["small drinking vessel", "container you sip a hot drink from"],
    "can": ["sealed metal tin", "cylindrical tin of preserved food"],
    "milk": ["carton of dairy drink", "box of white drink from cows"],
    "potato": ["starchy brown tuber", "root vegetable used for fries"],
    "bottled water": ["plastic bottle of drinking water", "clear bottle you drink from"],
    "wine": ["bottle of fermented grape drink", "glass bottle of red drink for dinner"],
    "sweet potato": ["orange fleshed tuber", "sweet root vegetable"],
    "bell pepper": ["crunchy hollow vegetable", "mild pepper used in salads"],
    "lemon": ["sour yellow citrus fruit", "fruit you squeeze for juice"],
    "croissant": ["flaky crescent pastry", "buttery breakfast roll"],
    "pear": ["sweet fruit shaped like a teardrop", "juicy green orchard fruit"],
    "squash": ["gourd vegetable", "large vegetable with a hard rind"],
    "cupcake": ["small frosted cake", "little dessert baked in a paper cup"],
    "tomato": ["round red salad fruit", "red fruit used for sauce"],
    "eggplant": ["purple glossy vegetable", "long dark purple vegetable"],
    # 출발 용기
    "cutting board": ["board used for chopping food", "flat slab you slice vegetables on"],
    "placemat": ["mat that goes under a dinner plate", "small table mat for one diner"],
    "plate": ["flat dish used for serving food", "round dish you eat a meal from"],
    "tray": ["flat carrier for bringing dishes to the table", "shallow serving board with a rim"],
    # 도착 용기
    "basket": ["woven container for carrying items", "open container with a handle for groceries"],
    "cardboard box": ["paper shipping container", "brown box used for moving things"],
    "pan": ["shallow pan for frying food", "flat cooking vessel with a handle"],
    "pot": ["deep vessel for boiling soup", "cooking vessel with tall sides"],
    "bowl": ["deep round dish for soup", "rounded dish for cereal"],
    "tiered basket": ["stacked wire basket with several levels", "multi level fruit stand"],
    "tiered shelf": ["small rack with several levels", "stepped stand with stacked shelves"],
    # DC 가구
    "drawer": ["sliding storage compartment", "pull out compartment of the cabinet"],
    "microwave": ["appliance that heats food with waves", "small oven for reheating leftovers"],
    "cabinet": ["cupboard with a hinged door", "storage cupboard on the table"],
}

# (a) L1 틀. {base} = 원문
FRAMES_L1 = [
    "could you {base} please",
    "id appreciate it if you would {base}",
    "i need you to {base}",
    "please {base} for me",
    "when you get a chance, {base}",
]

# (c) L3 무관한 맥락. {base} = 원문
CONTEXT_L3 = [
    "the kitchen has to be tidy before the guests arrive. {base}",
    "we are getting ready for dinner tonight. {base}",
    "{base}. after that we will start cleaning the counter",
    "my hands are full with the groceries right now. {base}",
    "it has been a long day in the kitchen. {base}",
]

# (b) L2/L5 구문 바꿈. DC: {obj} {fix},  PNP: {obj} {src} {dst}
PARAPHRASE_DC = [
    "grab the {obj}, put it inside the {fix} and shut the {fix}",
    "take the {obj}, store it in the {fix}, then close the {fix}",
    "lift the {obj} into the {fix} and push the {fix} closed",
    "move the {obj} into the {fix} and then shut it",
    "get the {obj} into the {fix} and close it afterwards",
]
PARAPHRASE_PNP = [
    "grab the {obj} off the {src} and put it into the {dst}",
    "take the {obj} from the {src} and set it in the {dst}",
    "lift the {obj} from the {src} and drop it into the {dst}",
    "move the {obj} that is on the {src} over to the {dst}",
    "transfer the {obj} from the {src} to the {dst}",
]

ORIG_DC = "pick up the {obj}, place it into the {fix} and close the {fix}"
ORIG_PNP = "pick the {obj} from the {src} and place it in the {dst}"


def _describe(noun: str, k: int) -> str:
    opts = DESCRIBE.get(noun)
    return opts[k % len(opts)] if opts else noun


def rewrite(lang: str, level: int, k: int) -> tuple[str, dict]:
    """원문 지시문 -> (섭동 지시문, 기록). k 는 변형마다 고정된 선택 인덱스."""
    m_dc, m_pnp = RE_DC.match(lang), RE_PNP.match(lang)
    if not (m_dc or m_pnp):
        return lang, {"matched": False}
    slots = (m_dc or m_pnp).groupdict()
    kind = "dc" if m_dc else "pnp"
    orig_t = ORIG_DC if m_dc else ORIG_PNP
    para_t = PARAPHRASE_DC if m_dc else PARAPHRASE_PNP
    unknown = [v for v in slots.values() if v not in DESCRIBE]

    if level == 1:
        out = FRAMES_L1[k % len(FRAMES_L1)].format(base=lang)
    elif level == 2:
        out = para_t[k % len(para_t)].format(**slots)
    elif level == 3:
        out = CONTEXT_L3[k % len(CONTEXT_L3)].format(base=lang)
    elif level == 4:
        s = {key: (v if key == "obj" else _describe(v, k)) for key, v in slots.items()}
        out = orig_t.format(**s)
    elif level == 5:
        s = {key: _describe(v, k) for key, v in slots.items()}
        out = para_t[k % len(para_t)].format(**s)
    else:
        raise ValueError(level)
    return out, {"matched": True, "template": kind, "slots": slots, "unknown_nouns": unknown}
