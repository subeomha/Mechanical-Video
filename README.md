<p align="center">
  <img src="Mechanical-Video_logo.png" alt="Mechanical Video 로고" width="360">
</p>

# Mechanical Video

Mechanical Video는 영상 속 인물을 다른 인물로 바꾸거나, 영상의 움직임을 그림 속 인물에 옮기는 MCP 서버입니다. Claude에게 말로 시키면 GPU 서버에서 영상을 만들어 내 컴퓨터로 가져옵니다. mechanical 시리즈에서 영상을 맡습니다.

영상 생성 모델은 공개된 것도 많습니다. 그런데 모델 하나만 돌려서는 쓸 만한 영상이 잘 나오지 않습니다. 직접 만들어 보면 네 가지 문제를 만납니다.
- **장면 전환**: 모델은 한 장면짜리 짧은 영상만 다룹니다. 화면이 여러 번 바뀌는 영상을 그대로 넣으면 장면이 뒤섞입니다.
- **작은 인물**: 모델은 원본을 줄여서 보기 때문에 멀리 찍힌 인물은 얼굴과 옷이 뭉개집니다.
- **배경과 소리**: 화면 전체를 새로 그리면 바꾸지 않을 배경까지 달라지고, 원본의 음악도 사라집니다.
- **남는 파일**: 여러 사람이 함께 쓰는 GPU 서버에 영상과 사진이 그대로 남습니다.

Mechanical Video는 영상을 장면으로 나누고, 장면마다 인물 둘레만 크게 만든 뒤 원본 위에 다시 합칩니다. 따라서 배경은 원본 화소로 남습니다. 소리는 원본의 음악을 그대로 옮깁니다. 또한 영상과 그림은 서버의 디스크에 쓰지 않으며, 작업이 끝나면 메모리에서도 지웁니다.

![Mechanical Video 아키텍처](docs/architecture.png)

## 작동 방식

1. **제출**: Claude가 원본 영상, 새 인물 그림, 설명 글을 MCP 서버에 넘깁니다. `mcp_server.py`가 필요한 구간만 잘라 크기와 프레임률을 맞춥니다. 소리는 다시 압축하지 않고 잘라 둡니다.
2. **장면 나누기**: `shots.py`가 화면이 바뀌는 곳을 찾습니다. 이어지는 장면은 나누지 않습니다.
3. **보내기**: SSH로 GPU 서버에 올립니다. `worker.py`는 작업을 한 번에 하나씩 돌리고, 다른 사람이 GPU를 쓰면 기다립니다.
4. **인물 찾기와 배치**: `focus.py`가 SAM 3.1로 장면마다 누가 나오는지 찾습니다. 그다음 인물이 지나간 자리만 잘라 크게 키우고, 새 인물을 원본 인물의 키나 머리 크기에 맞춰 놓습니다.
5. **영상 생성**: ComfyUI가 SCAIL-2로 장면을 하나씩 만듭니다.
6. **어긋나면 다시**: 새 인물이 원본 인물의 자리와 70%보다 덜 겹치면 다른 난수로 다시 만듭니다. 장면마다 두 번까지 다시 하고, 가장 잘 맞는 것을 씁니다.
7. **받기**: 내 컴퓨터가 결과를 자동으로 받습니다. 내용이 서버의 것과 같은지 sha256으로 확인한 뒤 서버에서 지웁니다.
8. **완성**: `composite.py`가 새 인물만 원본 위에 얹고, 장면을 한 편으로 이은 다음, 원본의 소리를 붙입니다.

## 두 가지 방식

| 방식 | 배경 | 화면 비율 | 소리 | 쓰는 때 |
|---|---|---|---|---|
| 인물 바꾸기 `replace` | 원본 영상 | 원본 영상 | 원본 그대로 | 영상은 두고 나오는 인물만 바꿀 때 |
| 움직임 옮기기 `animate` | 새 인물 그림 | 새 인물 그림 | 원본 그대로 | 그림 속 인물이 원본처럼 움직이게 할 때 |

- 한 번에 30초까지 만듭니다. `replace`는 장면이 여러 개인 영상도 한 번에 처리합니다.
- `replace`는 두세 사람을 각각 다른 인물로 바꿀 수 있습니다. 고르지 않은 사람과 사람이 없는 장면은 원본 그대로 남습니다.
- 원본의 소리가 AAC나 MP3이면 압축된 조각을 그대로 옮기므로 음질이 떨어지지 않습니다. 다른 형식은 mp4에 담을 수 있도록 AAC로 바꿉니다.

## 모델의 실수를 고치는 방법

생성 모델은 가끔 원본과 다른 화면을 그립니다. 아래 일곱 가지는 자동으로 찾아 고칩니다.

| 실수 | 고치는 방법 |
|---|---|
| 배경을 통째로 밝거나 어둡게 그림 | 배경의 색 차이를 재서 되돌리고, 인물의 가장자리는 배경이 섞인 비율만큼만 고침 |
| 화면이 조금 줄거나 밀림 | 배경의 무늬로 이동과 배율을 재서 인물을 제자리로 옮김 |
| 배경을 아예 다르게 그림 | 모델이 그린 배경을 버리고, 원래 인물을 지운 원본 위에 새 인물만 얹음 |
| 긴 장면의 뒤쪽에서 검은색이 뜸 | 장면의 앞부분과 견주어 더 뜬 만큼 누름 |
| 장면 첫머리에 그림의 바탕색이 샘 | 장면 앞에 네 화면을 더 붙여 만들고 버림 |
| 팔이나 뒷모습만 보여 두 사람을 혼동함 | 이름에 적힌 색이 화면의 인물에게 얼마나 많은지 재서 정함 |
| 몸의 일부만 나올 장면에 없는 부분까지 그림 | 원본 인물과 겹치는 정도를 재서 다시 만듦 |

## 설치

내 컴퓨터에는 [uv](https://docs.astral.sh/uv/)와 SSH가 필요합니다. 서버에는 Linux와 NVIDIA GPU가 필요하며, RTX 5090(32GB) 한 장에서만 시험했습니다. `sudo`는 쓰지 않습니다.

먼저 비밀번호 없이 `ssh gpu`로 접속되게 해 둡니다. 다른 이름을 쓰면 환경 변수 `MV_HOST`로 바꿉니다.

```
git clone https://github.com/subeomha/Mechanical-Video.git
cd Mechanical-Video
ssh gpu "mkdir -p work/mechanical_video"
scp server/* gpu:work/mechanical_video/
ssh gpu "cd work/mechanical_video && setsid nohup python3 install.py > install.log 2>&1 < /dev/null &"
```

모델 가중치는 약 33GB라서 이 저장소에 넣지 않았습니다. 대신 `install.py`가 `manifest.json`에 적힌 배포처에서 내려받고 sha256을 확인합니다. `install.log`의 마지막 줄이 "설치 끝"이면 도구를 등록합니다.

```
uv sync
claude mcp add mechanical-video -- uv run --directory "<이 폴더의 경로>" python -X utf8 mcp_server.py
```

## 도구

| 도구 | 하는 일 |
|---|---|
| `gpu_status` | 서버의 빈 메모리, 다른 사람의 작업, 대기열 확인 |
| `preview_inputs` | 원본의 장면들과 새 인물 그림을 한 장으로 보여 줌. 서버에는 보내지 않음 |
| `submit_video` | 작업을 제출하고 번호를 바로 돌려줌 |
| `video_status` · `list_videos` | 진행 상태와 최근 작업 20개 |
| `fetch_video` | 완성된 영상의 경로와, 원본과 결과를 견준 그림 |
| `cancel_video` | 이 도구로 제출한 작업만 취소 |

두 인물을 각각 바꿀 때는 아래처럼 제출합니다.

```json
{"video_path": "input.mp4",
 "prompt": "Two robots wave to each other in an empty white room, soft light from the left.",
 "people": [
   {"who": "orange robot", "image_path": "a_full.png", "views": ["a_face.png"], "look": "One is a round white robot with green lights on its chest."},
   {"who": "blue robot", "image_path": "b_full.png", "look": "The other is a tall silver robot with a square head."}]}
```

- `who`에는 원본에서 그 인물을 가리키는 말을, `look`에는 새 인물의 생김새와 옷을 영어로 적습니다. `who`에 색을 함께 적으면 두 사람을 덜 혼동합니다.
- `prompt`에는 모든 장면에 맞는 동작, 배경, 빛만 적습니다. 옷은 자세히 적을수록 끝까지 유지됩니다.
- `views`에는 같은 인물의 다른 그림을 넣습니다. 얼굴을 확대한 그림이 있으면 얼굴이 크게 나오는 장면에서 더 닮습니다.
- 구도를 먼저 볼 때는 `size="480p"`가 빠릅니다. 기본값은 720p입니다.
- 새 인물 그림의 색을 그대로 지키려면 `tuning={"relight": false}`를 줍니다. 다만 장면의 빛과 어울리지 않을 수 있습니다.

결과는 저장소 옆의 `Mechanical-Video Archive/<작업 번호>/result.mp4`에 저장합니다. 이 폴더는 저장소 바깥에 있어 git에 섞이지 않습니다. 자리를 바꾸려면 환경 변수 `MV_OUTPUTS`를 씁니다.

## 서버에 남기지 않는 것

영상과 그림은 서버의 메모리(`/dev/shm`)에만 둡니다. 디스크에는 쓰지 않으므로 서버가 꺼지면 함께 사라집니다. 작업이 어떻게 끝나든 아래 시점에 지웁니다.

| 때 | 지우는 것 |
|---|---|
| 생성이 끝남 | 입력 영상, 그림, 요청 글 |
| 내 컴퓨터가 결과를 받음 | 결과 영상 |
| 실패하거나 취소함 | 모두 |
| 결과를 1시간 동안 받지 않음 | 결과 영상 |
| GPU를 1시간, 차례를 2시간 넘게 기다림 | 작업을 그만두고 모두 |
| 올리다가 끊김 | 30분 뒤 모두 |
| 실행기가 갑자기 죽음 | 지켜보던 프로세스가 바로 모두 |

서버에는 상태와 글자 기록만 남습니다. 시간은 `server/worker.py`의 `CONFIG`에서 바꿉니다.

## 함께 쓰는 서버

- 다른 사람이 GPU를 쓰고 있으면 제출하지 않고 알립니다. 기다릴지 함께 쓸지는 사용자가 고릅니다.
- GPU가 3분 동안 계속 비어 있어야 시작합니다. 다른 사람이 이어 돌리는 실험 사이에 끼어들지 않기 위해서입니다.
- 만드는 도중에 다른 사람이 쓰기 시작하면 멈추고 다시 줄을 섭니다.
- 작업이 끝나면 ComfyUI를 내려 GPU를 비웁니다.

## 걸리는 시간

RTX 5090 한 장에서 잰 값입니다. GPU가 비기를 기다리는 3분은 뺐습니다. 장면을 다시 만들면 그만큼 더 걸립니다.

| 영상 길이 | 480p | 720p |
|---|---|---|
| 3초 | 약 1분 20초 | 약 3분 30초 |
| 7초 | 약 3분 20초 | 약 9분 |

## 시험

시험에는 도형으로 만든 가짜 영상만 씁니다. 코드를 고치면 다시 돌립니다.

| 시험 | 확인하는 것 |
|---|---|
| `tests/test_composite.py` | 정답을 아는 화면으로 색, 위치, 가장자리 보정을 확인. 내 컴퓨터만 사용 |
| `tests/test_flow.py [묶음]` | 제출부터 완성까지의 흐름, 원본 소리 유지, 취소, 서버에 남은 파일이 없는지 확인. 서버의 시험 폴더에서 GPU 없이 실행 |

```
uv run python -X utf8 tests/test_composite.py
uv run python -X utf8 tests/test_flow.py
```

만든 영상의 품질은 `tools/`의 스크립트로 잽니다. `evaluate.py`는 배경 보존과 움직임 일치를, `same.py`는 얼굴이 닮은 정도를 숫자로 보여 줍니다. 여러 설정을 견줄 때는 `experiment.py`에 `experiments/example.json` 같은 목록을 줍니다.

## 한계

- 새 인물 그림에 보이지 않는 부분은 모델이 지어내며, 만들 때마다 달라집니다. 그래서 온몸이 나온 그림이 가장 좋습니다.
- 빠르게 움직이는 순간에는 얼굴이 흐려지거나 손발의 색이 번질 수 있습니다.
- 새 인물의 옷 모양이 원래 인물과 크게 다르면 바닥의 그림자가 어긋날 수 있습니다.
- `animate`는 그림의 배경이 복잡하면 인물을 줄이지 못해 뻗은 손발이 잘릴 수 있습니다.
- 만드는 동안에는 입력 영상과 그림이 서버의 메모리에 올라갑니다. 믿을 수 있는 서버에서만 씁니다.

## 지킬 것

- 실존 인물의 영상이나 사진은 본인이 동의한 경우에만 씁니다.
- 원본의 음악에는 저작권이 있을 수 있습니다. 영상을 공개하기 전에 쓸 수 있는 음악인지 확인합니다.
- 모델의 사용 조건은 배포처마다 다릅니다. 아래는 배포 페이지에 적힌 라이선스입니다.

| 모델 | 하는 일 | 라이선스 |
|---|---|---|
| [SCAIL-2](https://huggingface.co/zai-org/SCAIL-2) | 영상 생성 | MIT |
| [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) | 글, 그림, 영상 부호화 | Apache 2.0 |
| [lightx2v](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v) | 생성 단계를 6번으로 줄임 | Apache 2.0 |
| [SAM 3.1](https://huggingface.co/facebook/sam3.1) | 인물 찾기 | SAM License |
| [SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) | 두 배로 키우기(선택) | Apache 2.0 |

## 저장소 구조

```
mcp_server.py                    MCP 서버. 입력을 다듬어 보내고 결과를 받음
shots.py                         장면 나누기
composite.py                     원본 위에 합치기, 소리 붙이기
server/
  worker.py                      GPU 서버의 작업 실행기
  focus.py                       인물 찾기, 잘라 키우기, 새 인물 배치
  install.py                     서버 설치
  manifest.json                  모델의 배포처와 sha256
  requirements.lock              서버의 파이썬 패키지 버전
tests/
  test_composite.py              합성 시험
  test_flow.py                   전체 흐름 시험
  fake_comfy.py                  시험에 쓰는 가짜 생성기
tools/
  experiment.py                  여러 설정을 차례로 만들고 표로 남김
  evaluate.py · same.py          품질을 숫자로 잼
  sheet.py                       여러 결과를 한 장으로 견줌
experiments/
  example.json                   실험 목록 예시
docs/
  architecture.png               위 아키텍처 그림
  make_architecture.py           아키텍처 그림 생성 코드
```
