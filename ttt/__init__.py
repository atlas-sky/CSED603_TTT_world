"""TTT-World: pretrained WAM 에 Test-Time Training 을 적용하는 프레임워크.

설계 원칙
---------
1. third_party/ 의 세 레포는 read-only. 수정이 필요하면 ttt/ 쪽에서 감싸거나
   patches/ 로 관리한다. 절대 직접 편집하지 않는다.
2. 관측/행동 스키마는 starVLA 의 raw example dict 를 그대로 쓴다
   ({"image", "lang", "state", "action"}). 새 스키마를 만들면 세 레포와 전부 어긋난다.
3. TTT 알고리즘(engine/, objectives/)은 모델을 모른다.
   모델을 아는 코드는 adapters/ 안에만 있다.
"""

__version__ = "0.1.0"
