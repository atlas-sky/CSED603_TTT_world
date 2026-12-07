# OpenCompass RULER 설정 — In-Place TTT 공식 eval_config/ruler_*.py 를 길이·모델을 환경변수로 받게 합친 판.
# 데이터셋 구성(QA·NIAH·VT·FWE·CWE 13개, 길이당 100 샘플), HuggingFaceBaseModel, max_out_len=64 는 공식과 같다.
#
# 공식과 다른 점 (의도적):
#   - generation_kwargs=dict(do_sample=False): 공식 models.py 의 gen_config(do_sample=False, temperature=0)는
#     HuggingFaceBaseModel 이 'Unused argument' 로 버린다. 그러면 모델의 generation_config.json 이 쓰이고
#     Qwen3-4B 는 샘플링(temperature 0.6)이 된다. 공식 의도(greedy)대로 명시한다.
#   - RULER_YARN=<factor>: Qwen3-4B(네이티브 40k)를 64k 이상에서 평가할 때 Qwen 권장 YaRN 을 켠다.
#
# 환경변수: RULER_MODEL_NAME, RULER_MODEL_PATH, RULER_LEN(4k|8k|16k|32k|64k|128k), RULER_WORK_DIR, [RULER_YARN], [RULER_NUM_SAMPLES]
import os

from mmengine.config import read_base
from opencompass.models import HuggingFaceBaseModel, HuggingFacewithChatTemplate
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask
from opencompass.utils.text_postprocessors import extract_non_reasoning_content

with read_base():
    from opencompass.configs.datasets.ruler.ruler_cwe_gen import cwe_datasets  # CWE
    from opencompass.configs.datasets.ruler.ruler_fwe_gen import fwe_datasets  # FWE
    from opencompass.configs.datasets.ruler.ruler_niah_gen import niah_datasets  # Niah
    from opencompass.configs.datasets.ruler.ruler_qa_gen import qa_datasets  # QA
    from opencompass.configs.datasets.ruler.ruler_vt_gen import vt_datasets  # VT
    from opencompass.configs.summarizers.groups.ruler import ruler_summary_groups

_LENS = {"4k": 4096, "8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072}
_name = os.environ["RULER_MODEL_NAME"]
_path = os.environ["RULER_MODEL_PATH"]
_len = os.environ["RULER_LEN"]
_yarn = os.environ.get("RULER_YARN")
NUM_SAMPLES = int(os.environ.get("RULER_NUM_SAMPLES", 100))

_model_kwargs = dict(torch_dtype="torch.bfloat16")
if _yarn:
    _model_kwargs["rope_scaling"] = dict(rope_type="yarn", factor=float(_yarn), original_max_position_embeddings=32768)

# RULER_CHAT=1: 채팅 모델(Qwen3-4B Instruct 행 검증용)은 채팅 템플릿으로 감싼다. 원문 그대로 넣으면 Qwen3 가 thinking 을
# 시작해 max_out_len=64 안에 답을 못 낸다. thinking 끄기는 tokenizer_config 의 템플릿을 패치한 뷰로 한다
# (pretrained/llm/Qwen3-4B-nothink) — OpenCompass 의 apply_chat_template 호출이 enable_thinking 을 넘기지 않기 때문.
model = dict(
    type=HuggingFacewithChatTemplate if os.environ.get("RULER_CHAT") else HuggingFaceBaseModel,
    abbr=_name,
    path=_path,
    model_kwargs=_model_kwargs,
    generation_kwargs=dict(do_sample=False),
    max_seq_len=131072,
    max_out_len=int(os.environ.get("RULER_MAX_OUT", 64)),   # 공식 64. 채팅 모델 검증만 256 (장황한 답이 64 에서 잘린다)
    batch_size=1,
    run_cfg=dict(num_gpus=1),
    pred_postprocessor=dict(type=extract_non_reasoning_content),
)
models = [model]

import_datasets = sum([qa_datasets, niah_datasets, vt_datasets, fwe_datasets, cwe_datasets], [])
# RULER_TASKS=cwe,niah_single_1,...: 13 태스크 중 일부만 (128k 처럼 긴 길이를 태스크 단위로 GPU 에 나눠 돌릴 때)
_tasks = os.environ.get("RULER_TASKS")
if _tasks:
    _keep = {"ruler_" + t for t in _tasks.split(",")}
    import_datasets = [d for d in import_datasets if d["abbr"] in _keep]
    assert import_datasets, f"RULER_TASKS={_tasks} 에 해당하는 데이터셋이 없다"
datasets = []
for dataset in import_datasets:
    d = dataset.deepcopy()
    d["tokenizer_model"] = _path
    d["abbr"] = d["abbr"] + "_" + _len
    d["num_samples"] = NUM_SAMPLES
    d["max_seq_length"] = _LENS[_len]
    datasets.append(d)

work_dir = os.path.join(os.environ["RULER_WORK_DIR"], _name, _len)

infer = dict(
    partitioner=dict(type=NumWorkerPartitioner),
    runner=dict(type=LocalRunner, max_num_workers=16, task=dict(type=OpenICLInferTask), retry=5),
)
eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, max_num_workers=32, task=dict(type=OpenICLEvalTask)),
)
summarizer = dict(dataset_abbrs=[f"ruler_{_len}"], summary_groups=sum([ruler_summary_groups], []))

# mmengine 이 설정의 최상위 변수를 전부 덤프한다 — 모듈 객체가 남으면 다시 읽을 때 SyntaxError.
del os
