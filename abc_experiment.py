"""
기울기 누적 실험: A(32장 배치) · B(8장 배치) · C(8장 × 4번 누적)

세 실험 모두
  - 같은 초기 가중치(init_weights.pt)에서 시작하고
  - 같은 학습 샘플 순서로
  - 같은 모델·손실·옵티마이저·에포크 수로 학습합니다.

실행: python abc_experiment.py
"""

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 0. 공통 설정 (과제 PDF 2장)
# ----------------------------------------------------------------------
LR = 0.1           # SGD 학습률
MOMENTUM = 0.0     # 모멘텀 없음
EPOCHS = 5         # 5에포크
BIG_BATCH = 32     # A가 한 번에 읽는 사진 수
SMALL_BATCH = 8    # B·C가 한 번에 읽는 사진 수
ACCUM_STEPS = BIG_BATCH // SMALL_BATCH   # C에서 기울기를 모으는 묶음 수 = 4
INIT_PATH = "init_weights.pt"            # 초기 가중치를 저장할 파일
SEED = 0                                 # 초기 가중치를 만들 때 쓰는 시드


# ----------------------------------------------------------------------
# 1. 데이터 준비
# ----------------------------------------------------------------------
def load_data():
    digits = load_digits()
    # 픽셀 값(0~16)을 16으로 나눠 0~1 범위로 만들고, 8×8 이미지를 길이 64 벡터로 펼칩니다.
    X = digits.images.reshape(len(digits.images), -1) / 16.0
    y = digits.target

    # 학습 1280장, 나머지 517장은 테스트용
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=42
    )

    # 학습 샘플 순서는 분할 결과 그대로 고정합니다. (에포크마다 섞지 않음)
    # 그래서 A의 첫 32장과 B·C의 첫 네 묶음(8장 × 4)은 똑같은 샘플입니다.
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    return X_train, y_train, X_test, y_test


# ----------------------------------------------------------------------
# 2. 모델과 초기 가중치
# ----------------------------------------------------------------------
def make_model():
    # Linear(64, 32) → ReLU → Linear(32, 10)
    # 마지막 10개 점수는 그대로 교차 엔트로피에 넣습니다. (softmax 따로 안 씀)
    return nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )


def save_initial_weights():
    # 모델 하나를 만들고 그 초기 가중치를 파일로 저장합니다.
    torch.manual_seed(SEED)
    model = make_model()
    torch.save(model.state_dict(), INIT_PATH)


def model_from_initial_weights():
    # 저장해 둔 초기 가중치를 불러와서, 매 실험을 똑같은 상태에서 시작합니다.
    model = make_model()
    model.load_state_dict(torch.load(INIT_PATH))
    return model


def first_linear_weight(model):
    # 첫 번째 Linear 층의 가중치 W를 복사합니다. (이후 학습으로 바뀌지 않도록 clone)
    return model[0].weight.detach().clone()


# ----------------------------------------------------------------------
# 3. 평가
# ----------------------------------------------------------------------
def evaluate(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        pred = model(X_test).argmax(dim=1)   # 10개 점수 중 가장 큰 것이 예측
    correct = (pred == y_test).sum().item()
    return correct, correct / len(y_test)


# ----------------------------------------------------------------------
# 4. 실험 A: 32장 평균 손실로 한 번 갱신
# ----------------------------------------------------------------------
def run_A(X_train, y_train):
    model = model_from_initial_weights()
    loss_fn = nn.CrossEntropyLoss()   # 평균 교차 엔트로피
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    step_count = 0
    W_first32 = None

    model.train()
    for epoch in range(EPOCHS):
        for start in range(0, len(X_train), BIG_BATCH):
            xb = X_train[start:start + BIG_BATCH]
            yb = y_train[start:start + BIG_BATCH]

            # zero_grad(): 이전 갱신 때 쌓인 기울기를 0으로 지웁니다.
            #   (안 지우면 PyTorch는 기울기를 계속 더해 버립니다.)
            optimizer.zero_grad()

            loss = loss_fn(model(xb), yb)   # 32장의 평균 손실

            # backward(): 손실을 각 가중치로 미분해서 기울기를 .grad에 "더합니다".
            loss.backward()

            # step(): .grad에 있는 기울기로 가중치를 실제로 바꿉니다. (W ← W - lr × grad)
            optimizer.step()
            step_count += 1

            # 첫 32장 = 첫 번째 배치를 처리한 직후의 W를 저장
            if W_first32 is None:
                W_first32 = first_linear_weight(model)

    return model, step_count, W_first32


# ----------------------------------------------------------------------
# 5. 실험 B: 8장 평균 손실로 매번 갱신
# ----------------------------------------------------------------------
def run_B(X_train, y_train):
    model = model_from_initial_weights()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    step_count = 0
    seen = 0          # 지금까지 처리한 사진 수 (첫 32장 시점을 찾기 위해)
    W_first32 = None

    model.train()
    for epoch in range(EPOCHS):
        for start in range(0, len(X_train), SMALL_BATCH):
            xb = X_train[start:start + SMALL_BATCH]
            yb = y_train[start:start + SMALL_BATCH]

            # zero_grad(): 매 묶음마다 기울기를 지웁니다. → 묶음끼리 기울기를 모으지 않음
            optimizer.zero_grad()

            loss = loss_fn(model(xb), yb)   # 8장의 평균 손실 (나누기 없음)

            # backward(): 이번 8장의 기울기를 계산
            loss.backward()

            # step(): 8장마다 바로 가중치를 바꿉니다. → 32장 동안 4번 바뀜
            optimizer.step()
            step_count += 1

            seen += len(xb)
            if W_first32 is None and seen == BIG_BATCH:
                W_first32 = first_linear_weight(model)

    return model, step_count, W_first32


# ----------------------------------------------------------------------
# 6. 실험 C: 8장씩 4번 기울기를 모은 뒤 한 번 갱신
# ----------------------------------------------------------------------
def run_C(X_train, y_train):
    model = model_from_initial_weights()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    step_count = 0
    W_first32 = None

    model.train()
    for epoch in range(EPOCHS):
        # 시작 전에 기울기를 한 번 지워 둡니다.
        optimizer.zero_grad()

        for i, start in enumerate(range(0, len(X_train), SMALL_BATCH)):
            xb = X_train[start:start + SMALL_BATCH]
            yb = y_train[start:start + SMALL_BATCH]

            loss = loss_fn(model(xb), yb)   # 8장의 평균 손실

            # 손실 나누기: 8장 평균 손실을 묶음 수(4)로 나눕니다.
            #   4묶음의 기울기를 더하면 (각 8장 평균 ÷ 4)의 합 = 32장 전체 평균이 되어,
            #   각 묶음이 32장 평균 손실과 같은 비중으로 반영됩니다.
            #   나누지 않으면 기울기가 A보다 4배 커집니다.
            loss = loss / ACCUM_STEPS

            # backward(): 기울기를 .grad에 "더합니다". 아직 zero_grad()를 안 했으므로
            #   이전 묶음의 기울기 위에 계속 쌓입니다. → 이것이 기울기 누적
            loss.backward()

            # 4번째 묶음까지 모았을 때만 갱신
            if (i + 1) % ACCUM_STEPS == 0:
                # step(): 모아 둔 32장 분량의 기울기로 가중치를 한 번 바꿉니다.
                optimizer.step()
                step_count += 1

                # zero_grad(): 갱신이 끝났으니 기울기를 지우고 다음 32장을 새로 모읍니다.
                #   (step() 전에 지우면 모은 기울기가 사라지고, 안 지우면 다음 32장에 섞입니다.)
                optimizer.zero_grad()

                # 첫 번째 갱신 = 첫 32장 처리 직후
                if W_first32 is None:
                    W_first32 = first_linear_weight(model)

    return model, step_count, W_first32


# ----------------------------------------------------------------------
# 7. 실행과 결과 출력
# ----------------------------------------------------------------------
def main():
    X_train, y_train, X_test, y_test = load_data()
    print(f"학습 {len(X_train)}장, 테스트 {len(X_test)}장")

    save_initial_weights()
    print(f"초기 가중치를 {INIT_PATH}에 저장했습니다.\n")

    results = {}
    for name, run in [("A", run_A), ("B", run_B), ("C", run_C)]:
        model, steps, W = run(X_train, y_train)
        correct, acc = evaluate(model, X_test, y_test)
        results[name] = (steps, W, correct, acc)

    W_A = results["A"][1]
    print(f"{'방법':<4} {'첫 32장 후 A와의 최대 차이':>26} {'총 갱신 횟수':>10} "
          f"{'정답 수/517':>11} {'정확도':>8}")
    for name in ["A", "B", "C"]:
        steps, W, correct, acc = results[name]
        # 같은 위치 가중치 차이의 절댓값 중 가장 큰 값 (과학적 표기법)
        max_diff = (W_A - W).abs().max().item()
        print(f"{name:<4} {max_diff:>26.6e} {steps:>10d} "
              f"{correct:>7d}/{len(y_test)} {acc:>8.4f}")


if __name__ == "__main__":
    main()
