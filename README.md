# Reality2Unity

겹치는 사진을 입력하면 카메라와 점군을 복원하고, 바닥을 Unity Terrain으로, 주변 표면을 충돌 판정이 있는 컬러 메시로 변환합니다. `python/`에서 복원과 변환을 실행하고, `unity/`에서 결과 씬을 엽니다. `notebooks/baseline_colab.ipynb`에는 복원 방식 비교 실험이 있습니다.

## 사진 폴더에서 Unity 맵 만들기

Python 3.12와 Unity 6000.0.85f1을 기준으로 확인했습니다. 밀집 복원에는 CUDA가 필요합니다. Windows에서 CPU용 PyCOLMAP을 쓴다면 [CUDA 지원 COLMAP 배포본](https://github.com/colmap/colmap/releases)의 `colmap.exe` 경로를 전달합니다. CUDA용 PyCOLMAP 환경에서는 `--colmap` 인수를 생략할 수 있습니다.

```powershell
python -m pip install -r python/requirements.txt
python python/main.py multiview "C:/Photos/MyPlace" "C:/Work/MyPlace" --colmap "C:/COLMAP/bin/colmap.exe" --unity-project unity --name MyPlace
```

Unity Hub에서 `unity/`를 열고 메뉴 **Reality2Unity → Generate scenes from map inputs**를 실행합니다. `Assets/Generated/MyPlace/MyPlace.unity`를 열어 Play를 누릅니다. 화면을 클릭한 뒤 WASD와 마우스로 이동하며, R로 시작 위치에 돌아갑니다. 명령에 `--unity-editor "C:/경로/Unity.exe"`를 넣으면 에디터 명령줄에서 씬까지 저장합니다. 이 경우 같은 프로젝트를 열어 둔 Unity 창을 먼저 닫습니다.

같은 사진과 해상도는 같은 작업 폴더의 카메라·깊이·점군을 재사용합니다. 사진이나 해상도를 바꿀 때는 작업 폴더를 새로 지정합니다. `--prepare-only`는 카메라와 왜곡이 보정된 사진까지 생성합니다.

## COLMAP과 DA3를 융합하기

CUDA용 PyTorch와 torchvision을 설치한 환경에서 DA3 의존성과 공식 소스를 준비합니다. 실험에서는 Tesla T4를 사용했습니다. `--method hybrid`를 붙이면 같은 사진 폴더 입력에서 COLMAP과 DA3 점군을 복원해 자동 융합합니다.

```powershell
python -m pip install -r python/requirements-da3.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git DA3
git -C DA3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
$env:PYTHONPATH = (Resolve-Path DA3/src).Path
python python/main.py multiview "C:/Photos/MyPlace" "C:/Work/MyPlace" --method hybrid --colmap "C:/COLMAP/bin/colmap.exe" --unity-project unity --name MyPlace
```

캐시된 `da3_depths.npz`와 `hybrid.ply`는 같은 작업 폴더에서 재사용합니다. 이미 컬러 PLY와 같은 좌표계의 카메라 모델을 보유했다면 점군부터 바로 Unity로 변환할 수 있습니다.

```powershell
python python/main.py map "C:/Work/MyPlace/hybrid.ply" "C:/Work/MyPlace/dense/sparse" --unity-project unity --name MyPlace
```

## 데모 빌드

시연할 씬을 생성한 후 Unity 실행 파일로 Windows 빌드를 만들 수 있습니다. 빌드에서 Tab을 누르면 다음 씬으로 이동합니다.

```powershell
$project = (Resolve-Path unity).Path
$demo = Join-Path (Get-Location) 'unity/Build/Reality2Unity.exe'
& "C:/Program Files/Unity/Hub/Editor/6000.0.85f1/Editor/Unity.exe" -batchmode -nographics -quit -projectPath $project -executeMethod PhotoMapScene.BuildWindowsDemo -demoOutput $demo
```

## 검증 결과

| 데이터셋 | 사진 | 자동 융합 복원률 | 자동 융합 정확도 |
| --- | ---: | ---: | ---: |
| Pipes | 14 | 71.79% | 76.16% |
| Terrace | 23 | 72.72% | 78.21% |

[비교 결과](docs/results/da3_hybrid_comparison.csv)는 기준 스캔과 5cm 거리에서 계산한 점군 점수입니다. 새 작업 폴더에서 COLMAP 경로를 Unity 씬까지 검증했고, DA3 융합 경로는 저장된 점군을 재사용해 맵을 생성했습니다. 가려진 영역이나 반사되는 창에는 빈 부분이 남습니다. 융합 규칙은 두 장면에서 실험했으며 제3의 장면에서는 추가 검증이 필요합니다.

데모 데이터 출처는 [ETH3D](https://www.eth3d.net/datasets)이며, [CC BY-NC-SA 4.0](https://www.eth3d.net/#license)이 적용됩니다. [DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE) 가중치는 CC BY-NC 4.0으로 제공됩니다.
