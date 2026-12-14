"""GR1-Plus: RoboCasa-GR1 tabletop 24 태스크에 LIBERO-Plus 의 7축 섭동을 건 env.

변형(variant) 하나 = (태스크, 섭동 축, 수준 1..5, 장면 시드, 섭동 파라미터).
변형 목록은 scripts/make_gr1_plus.py 가 만든 <GR1_PLUS_ROOT>/variants.jsonl 에 있고,
여기서는 그것을 읽어 실제 시뮬레이터에 적용만 한다. 각 축이 어디에 걸리는지:

  camera      egoview 카메라 외부 파라미터/화각  -> _reset_internal 뒤 sim.model 수정
  robot_init  팔 14관절 초기 자세               -> _reset_internal 뒤 qpos 수정
  language    지시문                           -> get_groot_observation 에서 교체
  light       장면 조명 + 헤드라이트           -> _reset_internal 뒤 sim.model 수정
  background  벽/바닥/테이블 텍스처            -> xml processor (hard reset 마다 적용)
  noise       정책 입력 이미지(256x256)        -> get_groot_observation 에서 손상
  layout      물체 초기 위치 이동 / 물체 추가   -> object_placements 수정 / distractor cfg 추가

third_party/ 와 benchmarks/ 는 수정하지 않는다. masked_gr1.py 와 같은 이유로 upstream 의
동적 클래스를 상속하지 않고 GrootRoboCasaEnv 를 직접 상속하며, robosuite env 인스턴스의
메서드를 인스턴스 속성으로 덮어써서 훅을 건다.

사용 (simulation_env.py 를 수정하지 않고, PYTHONPATH 에 레포 루트가 있어야 한다):
    --args.env_name "ttt.envs.gr1_plus:gr1_plus/<TASK>_<ROBOT>_Env__<selector>"
selector:
    all                 그 태스크의 모든 변형 (clean 포함)
    <axis>              그 축의 모든 수준
    <axis>_L<n>         그 축의 수준 n
    clean               섭동 없음 (같은 장면 시드의 짝 기준선)
reset 할 때마다 선택된 변형을 정해진 순서로 하나씩 돈다. LIBERO-Plus 처럼
변형당 1 에피소드로 평가하려면 n_episodes = 변형 수로 둔다(benchmark.json 의 groups 참고).

에피소드별 실제 적용값은 GR1_PLUS_EPISODE_LOG(jsonl 경로)가 있으면 거기에 한 줄씩 남는다.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import mujoco
import numpy as np
from gymnasium.envs.registration import register

from robocasa.utils.gym_utils.gymnasium_groot import GrootRoboCasaEnv

from ttt.envs.corruptions import corrupt
from ttt.envs.gr1_plus_language import rewrite
from ttt.paths import GR1_PLUS_ROOT

AXES = ("camera", "robot_init", "language", "light", "background", "noise", "layout")
CAMERA = "egoview"
ARM_JOINTS = {
    "right": ["robot0_r_shoulder_pitch", "robot0_r_shoulder_roll", "robot0_r_shoulder_yaw",
              "robot0_r_elbow_pitch", "robot0_r_wrist_yaw", "robot0_r_wrist_roll", "robot0_r_wrist_pitch"],
    "left": ["robot0_l_shoulder_pitch", "robot0_l_shoulder_roll", "robot0_l_shoulder_yaw",
             "robot0_l_elbow_pitch", "robot0_l_wrist_yaw", "robot0_l_wrist_roll", "robot0_l_wrist_pitch"],
}
CONFOUNDER_PREFIX = "gr1plus_confounder_"
# 정책 이미지는 레터박스(위아래 검은 띠)다. 노이즈는 카메라 영상에 생기는 것이므로 띠를 뺀
# 내용 영역에만 건다 (띠까지 손상시키면 안개가 띠를 밝히고 블러가 띠를 번지게 한다 — 실측).
# GrootRoboCasaEnv.process_img_cotrain: 1020x460 크롭 -> 720x480 -> 위아래 120 패딩 -> 256  => 행 43..213
# GrootRoboCasaEnv.process_img        : 1280x800 -> 위아래 240 패딩 -> 256                   => 행 48..208
CONTENT_ROWS = {"video.ego_view_bg_crop_pad_res256_freq20": (43, 213),
                "video.ego_view_pad_res256_freq20": (48, 208)}


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    """axis 둘레로 deg 만큼 도는 3x3 회전 (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


_LENS_CACHE: dict = {}


def _lens(img: np.ndarray, k: float) -> np.ndarray:
    """방사 왜곡: 출력 화소(정규화 반지름 r, 반대각선=1)가 원본의 r*(1+k r^2)/(1+k) 에서 온다."""
    import cv2
    h, w = img.shape[:2]
    key = (h, w, k)
    if key not in _LENS_CACHE:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        R = np.hypot(cx, cy)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = (xx - cx) / R, (yy - cy) / R
        s = (1 + k * (dx * dx + dy * dy)) / (1 + k)
        _LENS_CACHE[key] = ((cx + dx * s * R).astype(np.float32), (cy + dy * s * R).astype(np.float32))
    mx, my = _LENS_CACHE[key]
    return cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class GR1PlusEnv(GrootRoboCasaEnv):
    def __init__(self, *args, variants: list[dict], **kwargs):
        super().__init__(*args, **kwargs)
        if not variants:
            raise ValueError("variants 가 비어 있다")
        self.variants = variants
        self.variant: dict | None = None
        self._ep = 0
        self._record: dict = {}
        self._lang_cache: tuple[str, str] | None = None
        self._noise_rng = np.random.default_rng(0)
        self._log_path = os.environ.get("GR1_PLUS_EPISODE_LOG")
        # 정성 결과용: 정책이 실제로 받는 이미지를 FRAME_EVERY 스텝마다 jpg 로 남긴다 (비디오 대신 — 디스크)
        self._frame_dir = os.environ.get("GR1_PLUS_FRAME_DIR")
        self._frame_every = int(os.environ.get("GR1_PLUS_FRAME_EVERY", "120"))
        self._steps = 0
        self._success = False
        self._last_img = None
        self._install_hooks(self.env)

    # ================================================================ 훅 설치
    def _install_hooks(self, inner) -> None:
        inner._xml_processors.append(self._xml_processor)

        orig_reset_internal = inner._reset_internal

        def _reset_internal():
            self._pre_reset_internal(inner)
            orig_reset_internal()
            self._post_reset_internal(inner)

        inner._reset_internal = _reset_internal

        orig_distractors = inner._get_distractor_obj_cfgs

        def _get_distractor_obj_cfgs():
            return list(orig_distractors()) + self._confounder_cfgs(inner)

        inner._get_distractor_obj_cfgs = _get_distractor_obj_cfgs

    def _axis(self) -> str | None:
        # 세분화 스윕(make_gr1_plus_fine.py)은 category 가 'camera_yaw' 처럼 세부 이름이고
        # 어떤 섭동 경로를 탈지는 axis 필드로 준다. 원래 벤치마크는 axis 가 없어 category 를 쓴다.
        if self.variant is None:
            return None
        return self.variant.get("axis", self.variant["category"])

    def _p(self) -> dict:
        return self.variant["params"]

    # ================================================================ reset
    def reset(self, seed=None, options=None):
        self._flush_result()
        v = self.variants[self._ep % len(self.variants)]
        self._ep += 1
        self.variant = v
        scene_seed = int(v["scene_seed"])
        self._record = {"variant": v["id"], "category": v["category"], "level": v["level"],
                        "scene_seed": scene_seed}
        self._lang_cache = None
        self._noise_rng = np.random.default_rng(scene_seed + 7)
        # 장면(레이아웃·스타일·물체)은 env.rng 로 뽑힌다. 변형마다 고정해야 clean 과 짝이 맞는다.
        self.env.rng = np.random.default_rng(scene_seed)
        obs, info = super().reset(seed=scene_seed, options=options)
        info["gr1_plus_variant"] = v["id"]
        self._steps, self._success = 0, False
        self._finish_record()
        self._save_frame(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._steps += 1
        self._success |= bool(info.get("success", False))
        if self._steps % self._frame_every == 0:
            self._save_frame(obs)
        return obs, reward, terminated, truncated, info

    def close(self):
        self._flush_result()
        return super().close()

    POLICY_KEY = "video.ego_view_bg_crop_pad_res256_freq20"

    def _save_frame(self, obs, tag: str | None = None) -> None:
        img = obs.get(self.POLICY_KEY)
        if img is None:
            return
        self._last_img = img
        if not self._frame_dir or self.variant is None:
            return
        import cv2

        d = os.path.join(self._frame_dir, self.variant["id"])
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{tag or f't{self._steps:03d}'}.jpg"),
                    cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

    def _flush_result(self) -> None:
        """끝난 에피소드의 결과(성공 여부, 스텝 수)를 한 줄 남긴다. reset/close 에서 부른다.

        스텝을 한 번도 안 밟은 에피소드(평가 루프가 마지막에 부르는 여분의 reset 등)는 남기지 않는다."""
        if self.variant is None or self._steps == 0:
            return
        if self._last_img is not None:
            self._save_frame({self.POLICY_KEY: self._last_img}, tag=f"last_t{self._steps:03d}")
        if self._log_path:
            with open(self._log_path, "a") as f:
                f.write(json.dumps({"result": True, "variant": self.variant["id"],
                                    "category": self.variant["category"], "level": self.variant["level"],
                                    "success": bool(self._success), "steps": self._steps}) + "\n")
        self._steps = 0

    def _finish_record(self) -> None:
        inner = self.env
        self._record["objects"] = sorted(getattr(inner, "objects", {}).keys())
        if self._log_path:
            with open(self._log_path, "a") as f:
                f.write(json.dumps(self._record, default=float) + "\n")

    # ================================================================ background
    def _xml_processor(self, xml: str) -> str:
        if self._axis() == "light" and self._p()["subtype"] == "shadow":
            return self._shadow_quality(xml)
        if self._axis() != "background":
            return xml
        from robocasa.utils.texture_swap import (
            replace_counter_top_texture, replace_floor_texture, replace_wall_texture)

        rng = np.random.default_rng(0)  # 파일을 지정하므로 쓰이지 않는다
        tex = self._p()["textures"]
        if "wall" in tex:
            xml = replace_wall_texture(rng, xml, tex["wall"])
        if "floor" in tex:
            xml = replace_floor_texture(rng, xml, tex["floor"])
        if "table" in tex:
            xml = replace_counter_top_texture(rng, xml, tex["table"])
        self._record["textures"] = tex
        return xml

    @staticmethod
    def _shadow_quality(xml: str) -> str:
        """그림자 맵 해상도/범위는 렌더 컨텍스트를 만들 때 정해지므로 XML 단계에서 바꾼다.
        기본값(shadowsize 4096, shadowclip 1 x extent)으로는 그림자 가장자리가 계단처럼 깨진다."""
        import xml.etree.ElementTree as ET

        root = ET.fromstring(xml)
        vis = root.find("visual")
        if vis is None:
            vis = ET.SubElement(root, "visual")
        for tag, attrs in (("quality", {"shadowsize": "8192"}), ("map", {"shadowclip": "0.3"})):
            el = vis.find(tag)
            if el is None:
                el = ET.SubElement(vis, tag)
            for k, v in attrs.items():
                el.set(k, v)
        return ET.tostring(root).decode("utf8")

    # ================================================================ layout
    def _confounder_cfgs(self, inner) -> list[dict]:
        if self._axis() != "layout" or self._p()["subtype"] != "add":
            return []
        from robocasa.models.fixtures.fixture import FixtureType

        counter = getattr(inner, "counter", None)
        if counter is None:
            counter = inner.fixture_refs.get("counter", None) or inner.get_fixture(id=FixtureType.COUNTER)
        p = self._p()
        cfgs = []
        for i in range(int(p["n_objects"])):
            cfgs.append(dict(
                name=f"{CONFOUNDER_PREFIX}{i}",
                type="object",
                obj_groups=p["obj_groups"],
                graspable=True,
                max_size=tuple(p["max_size"]),
                placement=dict(
                    fixture=counter,
                    pos=tuple(p["region_pos"]),
                    size=tuple(p["region_size"]),
                    rotation=(-np.pi, np.pi),
                    ensure_object_boundary_in_range=False,
                    optional=True,          # 자리가 없으면 빼고 진행 (_load_model 무한 재시도 방지)
                ),
            ))
        return cfgs

    def _pre_reset_internal(self, inner) -> None:
        """object_placements 가 sim 에 적용되기 직전에 위치를 옮긴다."""
        if self._axis() != "layout" or self._p()["subtype"] != "displace":
            return
        places = getattr(inner, "object_placements", None)
        if not places or getattr(inner, "deterministic_reset", False):
            return
        # 물체와 그 아래 용기("X" 와 "X_container")는 같이 움직인다 — 따로 움직이면 물체가 용기에서 떨어진다.
        group = lambda n: n[: -len("_container")] if n.endswith("_container") else n  # noqa: E731
        groups = sorted({group(n) for n in places})
        rng = np.random.default_rng(int(self._p()["offset_seed"]))
        sigma = float(self._p()["sigma_cm"]) / 100.0
        offs = {g: rng.normal(0.0, sigma, size=2) for g in groups}
        new = {}
        for name, (pos, quat, obj) in places.items():
            pos = np.array(pos, dtype=float)
            pos[:2] += offs[group(name)]
            new[name] = (pos, quat, obj)
        inner.object_placements = new
        self._record["layout_offsets_cm"] = {g: (100 * o).round(2).tolist() for g, o in offs.items()}

    # ================================================================ 사후 적용 (카메라·조명·로봇)
    def _post_reset_internal(self, inner) -> None:
        axis = self._axis()
        if axis == "layout" and self._p()["subtype"] == "add":
            placed = sorted(n for n in getattr(inner, "object_placements", {}) if n.startswith(CONFOUNDER_PREFIX))
            self._record["confounders_requested"] = int(self._p()["n_objects"])
            self._record["confounders_placed"] = placed
        if axis not in ("camera", "light", "robot_init"):
            return
        m, d = inner.sim.model._model, inner.sim.data._data
        mujoco.mj_forward(m, d)
        if axis == "robot_init":
            self._apply_robot_init(m, d)
        elif axis == "camera":
            self._apply_camera(inner, m, d)
        elif axis == "light":
            self._apply_light(inner, m, d)
        mujoco.mj_forward(m, d)

    def _apply_robot_init(self, m, d) -> None:
        p = self._p()
        applied = {}
        for side in ("right", "left"):
            for name, delta in zip(ARM_JOINTS[side], p[f"delta_{side}"]):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                adr = m.jnt_qposadr[jid]
                q = d.qpos[adr] + delta
                if m.jnt_limited[jid]:
                    lo, hi = m.jnt_range[jid]
                    q = float(np.clip(q, lo, hi))
                applied[name] = round(float(q - d.qpos[adr]), 5)
                d.qpos[adr] = q
                d.qvel[m.jnt_dofadr[jid]] = 0.0
        self._record["robot_init_delta_applied"] = applied

    def _table_z(self, inner, d) -> float:
        counter = getattr(inner, "counter", None)
        try:
            return float(counter.pos[2] + counter.size[2] / 2.0)
        except Exception:  # noqa: BLE001
            places = getattr(inner, "object_placements", {}) or {}
            zs = [float(v[0][2]) for v in places.values()]
            return min(zs) if zs else 0.8

    def _apply_camera(self, inner, m, d) -> None:
        p = self._p()
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
        bid = m.cam_bodyid[cid]
        pc = d.cam_xpos[cid].copy()
        Rc = d.cam_xmat[cid].reshape(3, 3).copy()
        pb = d.xpos[bid].copy()
        Rb = d.xmat[bid].reshape(3, 3).copy()
        rec = {"subtype": p["subtype"], "before_pos": pc.round(4).tolist(), "before_fovy": float(m.cam_fovy[cid])}

        if p["subtype"] == "orbit":
            # LIBERO-Plus: 축점(테이블 중앙)을 중심으로 고도(rotate_around_y) 뒤 방위(rotate_around_z).
            # GR1 의 축점 = egoview 광축이 테이블 면과 만나는 점.
            fwd = -Rc[:, 2]
            z = self._table_z(inner, d)
            t = (z - pc[2]) / fwd[2] if fwd[2] < -0.05 else 0.7
            pivot = pc + t * fwd
            rec["pivot"] = pivot.round(4).tolist()
            ez = np.array([0.0, 0.0, 1.0])
            if p["elevation_deg"]:
                axis = np.cross(pc - pivot, ez)            # 이 축으로 + 회전하면 카메라가 올라간다
                R = _rot(axis, p["elevation_deg"])
                pc, Rc = pivot + R @ (pc - pivot), R @ Rc
            R = _rot(ez, p["azimuth_deg"])
            pc, Rc = pivot + R @ (pc - pivot), R @ Rc
        elif p["subtype"] == "fov_scale":
            # LIBERO-Plus 의 '축점에서 거리 s 배' 를 머리 카메라에서는 화각으로 옮긴다:
            # 거리를 s 배 늘리면 장면이 1/s 로 보이므로 같은 겉보기 크기가 되는 화각.
            # (머리 카메라를 실제로 뒤로 빼면 로봇 머리/몸통이 화면을 가린다.)
            f0 = np.deg2rad(m.cam_fovy[cid])
            m.cam_fovy[cid] = np.rad2deg(2 * np.arctan(np.tan(f0 / 2) * p["scale"]))
        elif p["subtype"] == "fov":
            # 세분화 스윕: 화각을 각도로 직접 지정한다 (fov_scale 과 같은 연산, 표현만 다름)
            m.cam_fovy[cid] = float(p["fovy_deg"])
        elif p["subtype"] == "rotate":
            # LIBERO-Plus: 카메라 위치는 그대로 두고 방향만 (end_point_rot, end_point_vertical).
            right = Rc[:, 0].copy()
            right[2] = 0.0
            Rc = _rot(right, p["pitch_deg"]) @ _rot([0, 0, 1], p["yaw_deg"]) @ Rc
        elif p["subtype"] == "roll":
            # 2026-12-14 추가: 광축 둘레 회전 (카메라가 비뚤게 달린 경우). 위치는 그대로.
            Rc = _rot(-Rc[:, 2], p["roll_deg"]) @ Rc
        elif p["subtype"] == "translate":
            # 2026-12-14 추가: 방향은 그대로 두고 카메라 좌표계 기준으로 위치만 옮긴다 (시차 발생).
            # dx = 화면 오른쪽(+) / dy = 화면 위쪽(+), 단위 m.
            pc = pc + Rc[:, 0] * float(p.get("dx_m", 0.0)) + Rc[:, 1] * float(p.get("dy_m", 0.0))
        else:
            raise ValueError(p["subtype"])

        # 월드 -> 부모 바디(robot0_head_pitch) 좌표로 되돌려 넣는다. 카메라는 계속 머리에 붙어 있다.
        m.cam_pos[cid] = Rb.T @ (pc - pb)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (Rb.T @ Rc).reshape(-1))
        m.cam_quat[cid] = q
        rec.update(after_pos=pc.round(4).tolist(), after_fovy=float(m.cam_fovy[cid]))
        self._record["camera"] = rec

    def _apply_light(self, inner, m, d) -> None:
        p = self._p()
        hl = m.vis.headlight
        rec = {"subtype": p["subtype"],
               "before": {"light_diffuse": m.light_diffuse.round(3).tolist(),
                          "headlight_diffuse": np.asarray(hl.diffuse).round(3).tolist()}}
        st = p["subtype"]
        if st == "intensity":
            f = float(p["factor"])
            for arr in (m.light_diffuse, m.light_ambient, m.light_specular):
                arr[:] = arr * f
            hl.diffuse[:] = np.asarray(hl.diffuse) * f
            hl.ambient[:] = np.asarray(hl.ambient) * f
            hl.specular[:] = np.asarray(hl.specular) * f
        elif st == "color":
            tint = np.asarray(p["tint_rgb"], float)
            for arr in (m.light_diffuse, m.light_ambient, m.light_specular):
                arr[:] = arr * tint[None]
            hl.diffuse[:] = np.asarray(hl.diffuse) * tint
            hl.ambient[:] = np.asarray(hl.ambient) * tint
        elif st in ("direction", "shadow"):
            t, a = np.deg2rad(p["tilt_deg"]), np.deg2rad(p["azimuth_deg"])
            dvec = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])
            center = np.array([0.0, 0.0, self._table_z(inner, d)])
            places = getattr(inner, "object_placements", {}) or {}
            if places:
                xy = np.mean([np.asarray(v[0])[:2] for v in places.values()], axis=0)
                center[:2] = xy
            for i in range(m.nlight):
                m.light_dir[i] = dvec
                m.light_pos[i] = center - 3.0 * dvec
                if st == "shadow":
                    m.light_castshadow[i] = 1
            # 헤드라이트(카메라에 붙은 조명, 기본 diffuse 0.4)가 장면 조명(0.3)보다 세서 방향을
            # 바꿔도 화면이 거의 그대로다(미리보기 실측). 헤드라이트를 줄이고 그만큼 장면 조명을
            # 키워 전체 밝기는 비슷하게 두되 '빛이 오는 방향' 이 보이게 한다.
            hs = float(p["headlight_scale"])
            hl.diffuse[:] = np.asarray(hl.diffuse) * hs
            hl.ambient[:] = np.asarray(hl.ambient) * hs
            m.light_diffuse[:] = np.clip(m.light_diffuse + (1 - hs) * 0.4, 0, 1)
        else:
            raise ValueError(st)
        rec["after"] = {"light_diffuse": m.light_diffuse.round(3).tolist(),
                        "light_dir": m.light_dir.round(3).tolist(),
                        "castshadow": m.light_castshadow.tolist(),
                        "headlight_diffuse": np.asarray(hl.diffuse).round(3).tolist(),
                        "headlight_ambient": np.asarray(hl.ambient).round(3).tolist()}
        self._record["light"] = rec

    # ================================================================ 관측 (언어·노이즈)
    def get_groot_observation(self, raw_obs):
        axis = self._axis()
        if axis == "language":
            orig = raw_obs.get("language", "")
            if self._lang_cache is None or self._lang_cache[0] != orig:
                new, info = rewrite(orig, int(self.variant["level"]), int(self._p()["k"]))
                self._lang_cache = (orig, new)
                self._record["language"] = {"original": orig, "perturbed": new, **info}
            raw_obs["language"] = self._lang_cache[1]
        obs = super().get_groot_observation(raw_obs)
        if axis == "noise":
            p = self._p()
            for k in list(obs):
                if k.startswith("video."):
                    img = np.array(obs[k])
                    r0, r1 = CONTENT_ROWS.get(k, (0, img.shape[0]))
                    img[r0:r1] = corrupt(img[r0:r1], p["type"], int(p["severity"]), self._noise_rng)
                    obs[k] = img
            self._record.setdefault("noise", {"type": p["type"], "severity": p["severity"],
                                              "keys": [k for k in obs if k.startswith("video.")]})
        elif axis == "lens":
            # 2026-12-14 추가: 방사 렌즈 왜곡 (정보 보존 기하 변환). k>0 이면 가운데가 커지고(barrel 보정 반대),
            # k<0 이면 가운데가 작아진다. 내용 영역의 모서리는 고정이라 빈 칸이 생기지 않는다.
            k = float(self._p()["k"])
            for key in list(obs):
                if key.startswith("video."):
                    img = np.array(obs[key])
                    r0, r1 = CONTENT_ROWS.get(key, (0, img.shape[0]))
                    img[r0:r1] = _lens(img[r0:r1], k)
                    obs[key] = img
            self._record.setdefault("lens", {"k": k})
        return obs


# ===================================================================== 등록
def load_variants(root=GR1_PLUS_ROOT) -> list[dict]:
    path = os.path.join(str(root), "variants.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def register_variants(root=GR1_PLUS_ROOT) -> int:
    """root/variants.jsonl 의 변형을 gym 에 등록한다. import 시 기본 root 로 한 번 불린다."""
    variants = load_variants(root)
    if not variants:
        print(f"[gr1_plus] {root}/variants.jsonl 이 없어 등록을 건너뛴다", flush=True)
        return 0
    return register_variant_list(variants)


def register_variant_list(variants: list[dict]) -> int:
    """변형 목록을 태스크별 묶음(all / 축 / 축_L<n>)과 변형 단위 id 로 gym 에 등록한다."""
    import gymnasium as gym

    by_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for v in variants:
        by_task[(v["env_name"], v["robot"])].append(v)
    n = 0

    def reg(gid: str, vs: list[dict], env_name: str, robot: str):
        nonlocal n
        if gid in gym.registry or not vs:
            return
        register(id=gid, entry_point=f"{__name__}:GR1PlusEnv",
                 kwargs=dict(env_name=env_name, robots_name=robot, variants=vs))
        n += 1

    for (env_name, robot), vs in by_task.items():
        stem = f"gr1_plus/{env_name}_{robot}_Env__"
        reg(stem + "all", vs, env_name, robot)
        for axis in sorted({v["category"] for v in vs}):     # 원래 7축 + clean, 또는 세분화 스윕 이름들
            sel = [v for v in vs if v["category"] == axis]
            reg(stem + axis, sel, env_name, robot)
            for lvl in sorted({v["level"] for v in sel}):
                reg(stem + f"{axis}_L{lvl}", [v for v in sel if v["level"] == lvl], env_name, robot)
        for v in vs:
            reg(f"gr1_plus/{v['id']}", [v], env_name, robot)
    return n


_N_REGISTERED = register_variants()
