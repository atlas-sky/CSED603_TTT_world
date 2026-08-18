"""어댑터 레지스트리. starVLA 의 FRAMEWORK_REGISTRY 와 같은 패턴을 의도적으로 따라간다."""

from __future__ import annotations

from typing import Callable, Type

from ttt.adapters.base import WamAdapter

_REGISTRY: dict[str, Type[WamAdapter]] = {}


def register(name: str) -> Callable[[Type[WamAdapter]], Type[WamAdapter]]:
    def deco(cls: Type[WamAdapter]) -> Type[WamAdapter]:
        if name in _REGISTRY:
            raise KeyError(f"adapter {name!r} 가 이미 등록됨")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def build_adapter(name: str, **kwargs) -> WamAdapter:
    if name not in _REGISTRY:
        raise KeyError(f"unknown adapter {name!r}. 등록된 것: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)
