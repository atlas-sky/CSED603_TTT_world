import inspect

import robocasa  # noqa: F401
from robocasa.environments.tabletop.tabletop import Tabletop

sig = inspect.signature(Tabletop.__init__)
ps = list(sig.parameters)
print("Tabletop.__init__ 파라미터 수:", len(ps))
print("VAR_KEYWORD 흡수:", any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))
print("camera/seg 관련:", [p for p in ps if "camera" in p or "seg" in p])

src = inspect.getsource(Tabletop.__init__)
i = src.find("super().__init__(")
print("\n=== super().__init__ 호출 ===")
print(src[i:i + 700] if i >= 0 else "(못 찾음)")
