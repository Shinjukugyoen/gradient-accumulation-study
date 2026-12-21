"""
조건 변경 실험: 장비가 한 번에 4장만 처리한다고 가정

목표는 여전히 A(32장 평균 손실로 한 번 갱신)를 재현하는 것입니다.
abc_experiment.py와 같은 데이터·모델·초기 가중치(init_weights.pt)를 쓰고,
처음 32장만 실행한 뒤 다음 두 값을 출력합니다.
  - optimizer.step() 실행 횟수
  - A 대비 첫 번째 Linear 층 가중치의 최대 차이

실행: python four_image_experiment.py
"""

import os

import torch
import torch.nn as nn

from abc_experiment import (
    LR, MOMENTUM, BIG_BATCH, INIT_PATH,
    load_data, save_initial_weights, model_from_initial_weights,
    first_linear_weight, run_A,
)

# ----------------------------------------------------------------------
# 영상에서 바꿔 볼 값 (여기 세 줄만 보면 됩니다)
# ----------------------------------------------------------------------
MICRO_BATCH = 4     # 한 번에 읽는 사진 수
NUM_CHUNKS = 8      # 기울기를 모은 뒤 갱신할 묶음 수
LOSS_DIVISOR = 8    # 각 묶음의 평균 손실을 나누는 값


# ----------------------------------------------------------------------
# 4장씩 NUM_CHUNKS번 기울기를 모은 뒤 한 번 갱신 (처음 32장만)
# ----------------------------------------------------------------------
def run_4(X_train, y_train):
    model = model_from_initial_weights()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    step_count = 0

    # 처음 32장만 사용합니다.
    X32 = X_train[:BIG_BATCH]
    y32 = y_train[:BIG_BATCH]

    model.train()
    # 시작 전에 기울기를 한 번 지워 둡니다.
    optimizer.zero_grad()

    for i, start in enumerate(range(0, len(X32), MICRO_BATCH)):
        xb = X32[start:start + MICRO_BATCH]
        yb = y32[start:start + MICRO_BATCH]

        loss = loss_fn(model(xb), yb)   # 4장의 평균 손실

        # 손실 나누기: 4장 평균 손실을 LOSS_DIVISOR로 나눕니다.
        loss = loss / LOSS_DIVISOR

        # backward(): 기울기를 .grad에 "더합니다". → 묶음마다 기울기가 쌓임
        loss.backward()

        # NUM_CHUNKS번째 묶음까지 모았을 때만 갱신
        if (i + 1) % NUM_CHUNKS == 0:
            # step(): 모아 둔 기울기로 가중치를 바꿉니다.
            optimizer.step()
            step_count += 1

            # zero_grad(): 갱신이 끝났으니 기울기를 지웁니다.
            optimizer.zero_grad()

    return step_count, first_linear_weight(model)


def main():
    X_train, y_train, X_test, y_test = load_data()

    # 저장해 둔 초기 가중치가 없으면 abc_experiment.py와 같은 방법으로 만듭니다.
    if not os.path.exists(INIT_PATH):
        save_initial_weights()
    print(f"초기 가중치: {INIT_PATH}")
    print(f"설정: {MICRO_BATCH}장씩, {NUM_CHUNKS}묶음마다 갱신, 손실 ÷ {LOSS_DIVISOR}\n")

    # 기준: A의 첫 32장 처리 직후 W
    _, _, W_A = run_A(X_train, y_train)

    steps, W_4 = run_4(X_train, y_train)

    # 같은 위치 가중치 차이의 절댓값 중 가장 큰 값 (과학적 표기법)
    max_diff = (W_A - W_4).abs().max().item()
    print(f"갱신 횟수(optimizer.step()): {steps}")
    print(f"A 대비 첫 번째 Linear 층 가중치 최대 차이: {max_diff:.6e}")


if __name__ == "__main__":
    main()
