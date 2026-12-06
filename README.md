# Reality2Unity
<p align="center">
<img src="https://img.shields.io/badge/made by-mir0173-red">
<img src="https://img.shields.io/badge/Unity-6000.0.85f1-yellow">
  <img src="https://img.shields.io/badge/Python-3.12-green">
</p>
한 장소를 여러 각도에서 찍은 사진으로 Unity 맵을 만드는 프로젝트다. 처음에는 사진 한 장에서 거리를 추정했고, 이후 여러 장을 합쳐 바닥과 건물등의 구조물을 3D로 만들어 봤다.

## 주차별 진행

- **1주차** — 이전 연구의 코드를 Colab에서 다시 실행했다.  [1주차 커밋](https://github.com/mir0173/Reality2Unity/commit/f3370e1)
- **2주차** — 카메라 초점거리 설정을 바꿔 보면서 사진에서 만든 3D 모양이 어떻게 달라지는지 비교했다. 결과를 `.ply` 형태의 파일로 저장했다. [2주차 커밋](https://github.com/mir0173/Reality2Unity/commit/2500055)
- **3주차** — 사진 여러 장을 함께 써서 복원했다. 사진의 렌즈 왜곡을 보정하고, 복원된 점들을 삼각형으로 이어 표면을 만들었다. [3주차 커밋](https://github.com/mir0173/Reality2Unity/commit/b90393c)
- **4주차** — 실외 Terrace 사진에서 해상도를 올리고 결과를 비교했다. 해상도를 높여도 벽이나 바닥이 일부 결손되는걸 확인했다. [4주차 커밋](https://github.com/mir0173/Reality2Unity/commit/ec6b885)
- **5주차** — Terrace에서 바닥과 벽이 어디까지 잡혔는지 확인했다. COLMAP과 DA3 결과를 합쳐 결손되는 부분을 줄여 봤다. [5주차 실험 커밋](https://github.com/mir0173/Reality2Unity/commit/6436d90)

마지막으로 복원한 점들에서 바닥을 골라 Unity 지형으로 만들고, 벽과 파이프는 표면에 충돌 판정을 붙였다. [Unity 연결 커밋](https://github.com/mir0173/Reality2Unity/commit/9c77299)

## 결과

기존 방식은 Pipes에서 파이프 주변이 많이 비었다. DA3를 같이 쓰니 더 많은 부분이 복원됐다. Terrace에서는 DA3 점을 전부 보탰을 때 위치가 어긋난 점도 많이 들어왔다. 그래서 두 방식이 비슷한 위치를 잡은 구간이 많은 경우에는 가까운 점을 위주로 보완하도록 했다.

| 장소 | 사진 수 | COLMAP 복원률 | DA3 + COLMAP 복원률 | DA3 + COLMAP 정확도 |
| --- | ---: | ---: | ---: | ---: |
| Pipes | 14장 | 20.87% | 71.79% | 76.16% |
| Terrace | 23장 | 66.52% | 72.72% | 78.21% |

복원률은 기준 스캔에서 5cm 안에 복원된 점이 있는 부분의 비율이다. 정확도는 반대로 복원된 점 중 기준 스캔에 가까운 점의 비율이다. 이 수치는 Unity로 옮기기 전 결과를 잰 값이다. 

<details open>
<summary>프로젝트 보고서</summary>
  
- [PDF 바로 보기](docs/report/Reality2Unity_Report.pdf)
- [LaTeX 원본](docs/report/latex/)
</details>

## 실행 방법

먼저 복원할 사진 폴더와 결과를 저장할 작업 폴더를 정한다. Windows에서 기본 Python 패키지를 설치했다면 `--colmap`으로 CUDA를 지원하는 `colmap.exe` 경로를 넘긴다.

```powershell
python -m pip install -r python/requirements.txt
python python/main.py multiview "C:/Photos/MyPlace" "C:/Work/MyPlace" --colmap "C:/COLMAP/bin/colmap.exe" --unity-project unity --name MyPlace
```

Unity Hub에서 `unity/`를 열고 **Reality2Unity → Generate scenes from map inputs**를 누른다. `Assets/Generated/MyPlace/MyPlace.unity`에서 Play를 누른 뒤, 화면을 클릭하고 WASD와 마우스를 사용한다. R은 시작 위치로 돌아가는 키다.
같은 사진으로 다시 돌릴 때는 이전 작업 폴더에 저장된 결과를 사용한다. 사진이나 해상도를 바꿀 때는 새 작업 폴더를 지정한다. `--prepare-only`는 카메라 정보와 보정 사진까지만 저장하고, `--unity-editor "C:/경로/Unity.exe"`를 추가하면 씬 저장까지 이어서 실행한다.

<details open>
<summary>DA3를 함께 사용하거나 기존 점군에서 시작하기</summary>

CUDA용 PyTorch와 torchvision을 설치한 뒤 아래 명령을 실행한다. 실험에서는 Colab을 사용했다.

```powershell
python -m pip install -r python/requirements-da3.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git DA3
git -C DA3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
$env:PYTHONPATH = (Resolve-Path DA3/src).Path
python python/main.py multiview "C:/Photos/MyPlace" "C:/Work/MyPlace" --method hybrid --colmap "C:/COLMAP/bin/colmap.exe" --unity-project unity --name MyPlace
```

같은 작업 폴더에 `da3_depths.npz`와 `hybrid.ply`가 있으면 다시 계산하지 않는다. 이미 복원한 점군과 그 점군에 대응하는 카메라 파일이 있으면 아래 명령으로 Unity 변환부터 시작한다.

```powershell
python python/main.py map "C:/Work/MyPlace/hybrid.ply" "C:/Work/MyPlace/dense/sparse" --unity-project unity --name MyPlace
```

</details>

<details open>
<summary>Windows 데모 빌드</summary>

씬을 만든 뒤 Windows 실행 파일을 빌드한다. 여러 씬을 넣은 데모는 Tab으로 씬을 바꾼다.

```powershell
$project = (Resolve-Path unity).Path
$demo = Join-Path (Get-Location) 'unity/Build/Reality2Unity.exe'
& "C:/Program Files/Unity/Hub/Editor/6000.0.85f1/Editor/Unity.exe" -batchmode -nographics -quit -projectPath $project -executeMethod PhotoMapScene.BuildWindowsDemo -demoOutput $demo
```

</details>

실험 셀은 [Colab 노트북](notebooks/baseline_colab.ipynb)에 있다.

데모에 사용한 사진 데이터는 ETH3D의 Pipes와 Terrace이며 CC BY-NC-SA 4.0이 적용된다.
