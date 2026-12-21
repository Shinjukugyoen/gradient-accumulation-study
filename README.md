# gradient-accumulation-study

딥러닝 기말 개인 프로젝트: 8장씩 기울기를 누적해서 32장 배치의 가중치 갱신을 재현할 수 있는지 비교합니다.
(scikit-learn digits 데이터, PyTorch)

| 실험 | 한 번에 읽는 사진 | 가중치를 갱신하는 시점 |
|---|---|---|
| A · 기준 | 32장 | 32장의 평균 손실로 한 번 갱신 |
| B · 작은 배치 | 8장 | 8장의 평균 손실로 매번 갱신 |
| C · 기울기 누적 | 8장 | 8장씩 네 번 기울기를 모은 뒤 한 번 갱신 (각 묶음 손실 ÷ 4) |

## 공통 설정

- 데이터: `load_digits()`, 픽셀 값 ÷ 16, 한 장을 길이 64 벡터로 펼침
- 분할: `train_test_split(train_size=1280, stratify=y, random_state=42)`, 나머지 517장은 테스트용
- 모델: `Linear(64, 32) → ReLU → Linear(32, 10)`
- 손실·옵티마이저: 평균 교차 엔트로피, SGD(학습률 0.1, 모멘텀 0), 5에포크
- 초기 가중치를 `init_weights.pt`에 저장한 뒤 A·B·C 모두 그 상태에서 시작
- 학습 샘플 순서는 분할 결과 그대로 고정 (에포크마다 섞지 않음)

## 필요한 패키지

- Python 3.9 이상
- `torch`
- `scikit-learn`
- `numpy`

```bash
pip install -r requirements.txt
```

## 실행 명령

```bash
python abc_experiment.py
```

GPU 없이 CPU에서 몇 초 안에 끝납니다. 실행하면 방법(A·B·C)마다 다음 값을 표로 출력합니다.

- 첫 32장 처리 직후 첫 번째 Linear 층 가중치의 A 대비 최대 차이 (과학적 표기법)
- `optimizer.step()` 총 실행 횟수
- 테스트 정답 수 / 517
- 정확도

### 4장 조건 실험 (영상용)

```bash
python four_image_experiment.py
```

한 번에 4장만 처리한다고 가정하고, 같은 초기 가중치에서 처음 32장만 실행합니다.
`optimizer.step()` 실행 횟수와 A 대비 첫 번째 Linear 층 가중치 최대 차이를 과학적 표기법으로 출력합니다.
묶음 수(`NUM_CHUNKS`)와 손실을 나누는 값(`LOSS_DIVISOR`)은 파일 위쪽에 있습니다.

## 파일

- `abc_experiment.py`: A·B·C 실험 코드
- `four_image_experiment.py`: 4장 조건 실험 코드
- `requirements.txt`: 필요한 패키지 목록
