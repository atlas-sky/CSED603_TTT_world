"""gr1_unified.*_1000 의 meta 4개만 받는다 (download_heldout_gr1.py 가 태스크 문장 짝짓기에 쓴다)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
R = "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
out = sys.argv[1]
ds = [f.path for f in HfApi().list_repo_tree(R, repo_type="dataset")
      if f.path.startswith("gr1_unified.") and f.path.endswith("_GR1ArmsAndWaistFourierHands_1000")]
print(len(ds), "dirs", flush=True)
fs = [f"{d}/meta/{m}" for d in ds for m in ("info.json", "tasks.jsonl", "episodes.jsonl", "modality.json")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda p: hf_hub_download(R, p, repo_type="dataset", local_dir=out), fs))
print("meta ok", flush=True)
