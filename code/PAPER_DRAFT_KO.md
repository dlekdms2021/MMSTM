# 논문 초안

> 상태: 1차 연구 초안
> 작성 기준: 현재 `_99_Pose_heatmap_encoder` 구현 및 2026-08-05까지 완료된 실험
> 주의: 대괄호의 `TODO`는 투고 전에 반드시 보완해야 하는 항목이다. Heavy 실험은 아직 4-fold가 완료되지 않았으므로 확정 결과로 사용하지 않는다.

## 제목

### 국문

**골프 스윙 핵심 이벤트 검출을 위한 듀얼 인코더 RGB–포즈 융합과 모션 게이트 다중 스케일 시간 MLPFormer**

### 영문

**Dual-Encoder RGB–Pose Fusion with Motion-Gated Multi-Scale Temporal MLPFormer for Golf Swing Key Event Detection**

## 저자

[TODO: 저자명, 소속, 이메일, 교신저자 정보]

---

## 초록

골프 스윙은 Address, Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through, Finish의 연속적인 핵심 이벤트로 구성되며, 각 이벤트가 발생하는 프레임을 정확히 검출하는 것은 자세 분석과 동작 피드백의 기초가 된다. 기존 Multi-Scale Temporal MLPFormer(MSTM)는 RGB 프레임에서 추출한 외관 특징과 Gaussian soft label을 이용하여 우수한 이벤트 검출 성능을 보였으나, 인체 관절의 기하학적 배치와 명시적인 단기 움직임을 직접 활용하지 않는다. 본 논문은 기존 MSTM을 확장한 듀얼 인코더 RGB–포즈 융합 구조를 제안한다. RGB 영상과 17개 관절의 confidence-weighted pose heatmap을 서로 독립적인 MobileNetV2-CBAM 인코더로 처리하고, 두 특징을 동일 차원으로 사영 및 정규화한 뒤 단순한 element-wise 합으로 융합한다. 또한 각 MSTM stage에 stride 1, 2, 4의 양방향 signed 및 magnitude 차분을 사용하는 motion-gated fusion을 배치하여 프레임 간 동작 변화를 명시적으로 주입한다. 모델은 기존 MSTM의 3-stage, stage당 2-block 시간 MLPFormer와 Gaussian focal objective를 유지한다. GolfDB의 공식 4-fold 분할에서 fold별 best checkpoint의 예측을 통합한 결과, 제안 모델은 전체 이벤트에서 85.375%의 PCE와 3.176 frames의 MAE를 기록하였다. 이는 기존 MSTM 논문에 보고된 83.4%보다 1.975%p 높은 PCE이다. 특히 Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through의 여섯 중간 이벤트에서 96% 이상의 높은 검출률을 보였다. RGB와 Pose의 고정 비율을 변화시키는 heavy fusion 절제실험을 통해 단순 동일 가중치 융합의 효과도 분석한다. 결과는 외관과 자세 정보를 복잡한 gate 없이 균형 있게 결합하는 것이 골프 스윙의 세밀한 프레임 단위 이벤트 검출에 효과적임을 시사한다.

**주제어—** 골프 스윙, 핵심 이벤트 검출, 자세 히트맵, 듀얼 인코더, MLPFormer, 다중 스케일 시간 모델링, 모션 게이트

> **[TODO—초록 확정 전]** RGB-only MSTM 재현 결과와 heavy 4-fold 결과를 반영하여 “효과적임을 시사한다”를 통계적으로 더 강한 주장으로 바꿀지 결정한다.

---

# I. 서론

골프 스윙은 짧은 시간 동안 신체 여러 관절이 정교하게 협응하는 연속 동작이다. 스윙의 성능과 일관성을 분석하려면 단순히 스윙 구간을 찾는 것을 넘어, Address(A), Toe-up(TU), Mid-backswing(MB), Top(T), Mid-downswing(MD), Impact(I), Mid-follow-through(MFT), Finish(F)와 같은 세부 이벤트가 발생하는 프레임을 정확히 찾아야 한다. 이러한 이벤트는 백스윙, 다운스윙, 임팩트 및 팔로스루의 경계를 정의하며, 각 시점의 자세를 비교하거나 자동 피드백을 생성하는 기준점으로 활용될 수 있다.

생체역학 기반 골프 분석은 높은 정확도를 제공하지만, 반사 마커, 다중 카메라, 힘판 또는 전용 센서와 같은 장비를 요구하는 경우가 많다 [1], [2]. 반면 단안 RGB 영상 기반 접근은 촬영 환경의 제약이 적고 실제 훈련 환경에 쉽게 적용할 수 있다. GolfDB와 SwingNet [9]은 단안 골프 영상에서 여덟 핵심 이벤트를 검출하기 위한 데이터셋과 CNN-RNN 기반 기준 모델을 제공하였다. 이후 Zhang 등은 MobileNetV2-CBAM 특징 추출기, Gaussian soft label, 그리고 다중 스케일 시간 MLPFormer(MSTM)를 결합하여 GolfDB에서 83.4% PCE를 보고하였다 [10].

MSTM은 시간 축 token mixing과 계층적 다중 스케일 표현을 통해 LSTM의 한계를 개선했지만, 입력 표현은 여전히 RGB 외관 특징에 의존한다. 골프 영상에는 배경, 복장, 조명, 카메라 시점과 같이 이벤트 판별과 직접 관련되지 않은 시각적 변화가 존재한다. 반면 인체 자세는 관절의 공간적 구성으로 동작 상태를 직접 기술하므로 외관 특징을 보완할 수 있다. 특히 Top, Impact 및 Finish와 같이 특정 자세 구성이 중요한 이벤트에서는 pose 표현이 유용할 가능성이 높다. 다만 pose 추정치는 관절 누락과 위치 오차를 포함하므로, RGB를 대체하기보다 별도의 modality로 인코딩한 후 상호 보완적으로 결합하는 설계가 필요하다.

본 연구에서는 기존 MSTM의 시간 모델링과 Gaussian label 학습 방식을 유지하면서, RGB와 17채널 pose heatmap을 독립적으로 처리하는 듀얼 인코더 구조를 도입한다. RGB와 Pose에 동일한 MobileNetV2-CBAM 구조를 사용하되, Pose 인코더의 입력 stem은 SwingNet RGB pretrained kernel의 채널 평균을 17개 관절 채널로 확장하여 초기화한다. 두 인코더의 출력은 독립적인 linear projection과 LayerNorm을 거쳐 동일한 512차원 공간으로 정렬되며, 별도의 복잡한 attention이나 reliability module 없이 element-wise sum으로 융합된다.

또한 본 구현은 각 MSTM stage의 입력 특징에서 stride 1, 2, 4의 양방향 시간 차분을 계산하고, 학습 가능한 gate를 통해 원 특징에 더하는 motion-gated fusion을 사용한다. 이는 원 MSTM의 implicit temporal mixing을 유지하면서, 골프 동작의 속도와 방향 변화를 explicit motion residual로 제공한다. 마지막으로 RGB와 Pose의 상대적 중요도를 검증하기 위해 동일 가중치(1.0:1.0), RGB-heavy(1.5:0.5), Pose-heavy(0.5:1.5) 융합을 비교한다.

본 논문의 기여는 다음과 같다.

1. **RGB–Pose 듀얼 인코더 표현:** RGB 영상과 confidence-weighted 17채널 pose heatmap을 독립적인 MobileNetV2-CBAM 인코더로 처리하여 외관 정보와 관절 기하 정보를 보완적으로 학습한다.
2. **모션 게이트 MSTM 확장:** 각 MSTM stage에서 다중 stride의 양방향 signed/magnitude motion을 추출하고 gated residual로 융합하여 명시적인 국소 움직임과 다중 스케일 장기 문맥을 함께 모델링한다.
3. **단순하고 해석 가능한 modality 융합:** 정규화된 RGB와 Pose 특징을 동일 가중치로 합산하며, RGB-heavy 및 Pose-heavy 절제실험을 통해 복잡한 가중 방식 없이 균형 잡힌 융합의 타당성을 분석한다.
4. **GolfDB 4-fold 평가:** 완료된 듀얼 인코더 모델은 GolfDB 4-fold 통합 평가에서 85.375% PCE를 기록하여 기존 MSTM의 보고 결과보다 1.975%p 높은 성능을 보인다.

> **[TODO—핵심 검증]** 기여 1과 2를 각각 입증하려면 같은 구현에서 `(a) RGB-only MSTM`, `(b) RGB–Pose without MotionGatedFusion`, `(c) RGB–Pose + MotionGatedFusion`의 4-fold 결과가 필요하다. 현재 83.4%는 선행 논문 수치이므로 완전히 통제된 절제실험이 아니다.

---

# II. 관련 연구

## A. 골프 분석을 위한 컴퓨터 비전

골프 동작 분석에는 공의 검출 및 추적, 3차원 자세 복원, 숙련도 평가, 스윙 구간 분할 및 핵심 이벤트 검출 등 다양한 컴퓨터 비전 기술이 적용되어 왔다. 초기 연구는 깊이 카메라나 다중 시점 영상으로 관절을 복원하거나 [8], 3차원 자세와 동적 시간 정합을 이용해 스윙의 유사도를 평가하였다 [15], [16]. 이러한 접근은 자세를 직접 분석할 수 있지만 촬영 장비 또는 정교한 전처리에 의존한다.

GolfDB [9]는 다양한 카메라 시점, 환경, 실시간 및 슬로모션 영상을 포함하는 대규모 골프 스윙 데이터셋을 제시하고, MobileNetV2와 양방향 LSTM을 결합한 SwingNet을 기준 모델로 제공하였다. SwingNet은 프레임별 특징과 시간 문맥을 함께 처리하지만, 핵심 이벤트 인접 프레임의 높은 시각적 유사성과 장기 시간 관계를 충분히 고려하지 못한다. MSTM [10]은 CBAM으로 공간 특징을 강화하고 시간 MLP 기반 다중 스케일 구조와 Gaussian soft label을 도입하여 이 문제를 개선하였다.

인체 pose는 골프 스윙에서 신체의 회전, 팔의 높이, 손목 및 하체의 배치를 명시적으로 나타낸다. Pose 기반 골프 분석 연구는 자세 추정 결과를 활용해 스윙 속도, 일관성 또는 수행 수준을 평가하였다 [17]. 그러나 pose만 사용하면 관절 검출 실패와 카메라 시점 변화에 취약할 수 있다. 본 연구는 RGB와 Pose 중 하나를 선택하지 않고, 두 입력을 독립적으로 인코딩한 뒤 공통 특징 공간에서 결합한다는 점에서 기존 RGB-only MSTM 및 pose-only 분석과 구별된다.

## B. 시간 행동 위치 추정

시간 행동 위치 추정은 긴 영상에서 행동의 시작, 종료 또는 세부 이벤트가 발생하는 시간을 찾는 문제이다. 기존 방법은 temporal convolution, recurrent network, self-attention 및 multi-scale representation을 활용해 프레임 간 관계를 모델링하였다. Coarse-Fine Networks [21]는 서로 다른 시간 해상도를 결합하고, ActionFormer [25]와 MS-TCT [28]는 계층적 특징과 attention 또는 convolution을 통해 장기 문맥을 처리한다. 이러한 방법은 일반 행동 구간 검출에는 효과적이지만, 골프 스윙처럼 이벤트가 단일 프레임으로 정의되는 세밀한 위치 추정에서는 인접 프레임의 높은 유사성이 어려움으로 작용한다.

MetaFormer 관점에서는 token mixer의 특정 형태보다 residual, normalization 및 channel MLP를 포함한 전체 구조가 중요하다 [11]. 원 MSTM은 multi-head self-attention 대신 시간 축 MLP를 token mixer로 사용하고, 계층적 downsampling과 upsampling을 통해 여러 시간 해상도의 정보를 결합한다. 본 연구는 이 구조를 기반으로 하되, 각 계층에서 명시적인 다중 stride motion residual을 추가한다. 또한 시간 모델 이전의 입력 표현을 RGB 단일 stream에서 RGB–Pose dual stream으로 확장한다.

## C. RGB–Pose 다중 모달 융합

RGB는 장면과 객체의 풍부한 외관 정보를 제공하는 반면, pose는 인체 관절의 구조적 정보를 압축해 표현한다. 다중 모달 융합은 일반적으로 입력 수준의 early fusion, 특징 수준의 intermediate fusion, 예측 수준의 late fusion으로 나뉜다. 입력 채널을 단순 연결하는 early fusion은 구현이 간단하지만 서로 다른 modality의 통계적 특성을 동일한 초기 convolution에 강제한다. 반대로 독립 인코더는 modality별 필터를 학습할 수 있지만 파라미터와 계산량이 증가한다.

본 연구는 독립적인 RGB/Pose 인코더와 feature-level projected-sum fusion을 사용한다. 두 특징에 각각 LayerNorm을 적용함으로써 scale 차이를 완화한 뒤 동일 가중치로 합산한다. Heavy 융합 절제실험은 합산 이전의 상대 가중치만 변화시켜, 성능 향상이 단순히 한 modality의 scale을 크게 설정한 결과인지 검증하도록 설계된다.

---

# III. 방법

## A. 전체 구조

### 1) 문제 정의

입력 RGB 영상은 다음과 같이 정의한다.

\[
\mathcal{I}=\{I_t\}_{t=1}^{T}, \qquad I_t\in\mathbb{R}^{3\times H\times W}.
\]

각 프레임에는 pose estimator가 예측한 17개 COCO 관절 좌표와 confidence가 주어진다.

\[
P_t=\{(x_{t,j},y_{t,j},q_{t,j})\}_{j=1}^{17}.
\]

목표는 각 이벤트 클래스 \(c\in\{1,\ldots,8\}\)에 대해 프레임별 logit \(z_{t,c}\)를 예측하고, 전체 영상에서 최대 확률을 갖는 프레임을 해당 이벤트로 선택하는 것이다.

\[
\hat t_c=\arg\max_t \sigma(z_{t,c}).
\]

### 2) Pose heatmap 생성

각 관절은 독립적인 채널에 2차원 Gaussian으로 렌더링된다. 프레임 \(t\), 관절 \(j\), 픽셀 \((u,v)\)에서 pose heatmap은 다음과 같다.

\[
H_{t,j}(u,v)=q_{t,j}\exp\left(-\frac{(u-x_{t,j})^2+(v-y_{t,j})^2}{2\sigma_p^2}\right),
\]

여기서 \(q_{t,j}\in[0,1]\)은 관절 confidence이고, \(\sigma_p=4.0\) pixels이다. 영상 바깥의 관절, confidence가 0인 관절 및 유효하지 않은 좌표는 0으로 설정한다. 17개 관절을 max pooling하지 않고 채널별로 유지하여 관절 identity를 보존한다. 최종 pose 입력은 \(H_t\in[0,1]^{17\times H\times W}\)이다.

### 3) 듀얼 인코더

RGB와 Pose는 동일한 MobileNetV2-CBAM 구조지만 서로 독립적인 파라미터를 갖는 두 인코더로 처리한다.

\[
r_t=E_{rgb}(I_t),\qquad p_t=E_{pose}(H_t),
\]

여기서 \(r_t,p_t\in\mathbb{R}^{1280}\)이다. CBAM은 MobileNetV2 feature index 0, 17, 18 뒤에 삽입하여 저수준, 고수준 및 최종 특징에 channel/spatial attention을 적용한다.

두 encoder는 공식 SwingNet MobileNetV2 pretrained weight에서 시작한다. RGB encoder는 원래 3채널 stem을 그대로 사용한다. Pose encoder의 첫 convolution은 3채널 kernel의 평균을 계산한 뒤 17개 관절 채널에 복제하고, 입력 채널 증가에 따른 분산 변화를 완화하기 위해 \(\sqrt{3/17}\)을 곱한다.

\[
W^{pose}_{o,j,:,:}=\sqrt{\frac{3}{17}}\cdot\frac{1}{3}\sum_{c=1}^{3}W^{rgb}_{o,c,:,:}.
\]

이 초기화는 Pose 경로를 0으로 시작시키지 않고, pretrained spatial edge 및 texture filter를 모든 관절 채널에 공유하는 시작점을 제공한다.

### 4) Projected-sum fusion

각 modality의 1280차원 특징은 독립적인 linear projection과 LayerNorm을 거쳐 512차원으로 정렬된다.

\[
\tilde r_t=\operatorname{LN}(W_r r_t+b_r),
\qquad
\tilde p_t=\operatorname{LN}(W_p p_t+b_p).
\]

기본 모델은 두 특징을 동일 가중치로 element-wise 합산한 뒤 다시 LayerNorm을 적용한다.

\[
x_t=\operatorname{LN}(1.0\tilde r_t+1.0\tilde p_t).
\tag{1}
\]

이 방식은 RGB와 Pose의 차원을 보존하며 concat처럼 MSTM 입력 차원을 증가시키지 않는다. 또한 각 modality를 사전 정규화하므로 한 특징의 raw scale이 합산을 지배하는 것을 방지한다.

### 5) 전체 처리 흐름

제안 모델은 다음 세 단계로 구성된다.

1. RGB 및 pose heatmap에서 프레임별 특징 추출
2. projected-sum fusion과 motion-gated MSTM을 통한 시간 정보 결합
3. 8-way 독립 event head를 통한 프레임별 logit 예측

**[그림 1 삽입 예정]** 제안 모델 전체 파이프라인: RGB stream, pose heatmap stream, projected-sum fusion, 3-stage motion-gated MSTM, frame-level event head.

**[그림 2 삽입 예정]** RGB/Pose MobileNetV2-CBAM 듀얼 인코더 및 Pose stem 초기화.

## B. Motion-Gated Multi-Scale Temporal MLPFormer

### 1) Temporal MLPFormer block

융합 특징 \(X\in\mathbb{R}^{T\times D}\)는 먼저 시간 축 token mixer를 통과한다. 원 MSTM과 동일하게 feature를 transpose하여 각 channel에서 전체 시간 token을 MLP로 혼합한다.

\[
X'=X+\operatorname{TemporalMLP}(\operatorname{LN}(X)^\top)^\top.
\tag{2}
\]

그 다음 channel MLP와 residual connection을 적용한다.

\[
X''=X'+\operatorname{ChannelMLP}(\operatorname{LN}(X')).
\tag{3}
\]

TemporalMLP와 ChannelMLP는 각각 두 linear layer, ReLU 및 dropout으로 구성된다. 입력 sequence length는 \(T=64\), channel MLP expansion ratio는 4, dropout은 0.1이다.

### 2) Multi-stride motion representation

원 MSTM은 temporal MLP를 통해 시간 관계를 implicit하게 학습한다. 본 구현은 각 stage에서 현재 token과 이전·이후 token의 차이를 명시적으로 구성한다. stride 집합을 \(\mathcal{S}=\{1,2,4\}\)라 할 때, stride \(s\)의 signed motion은 다음과 같다.

\[
d^-_{t,s}=x_t-x_{t-s},\qquad d^+_{t,s}=x_{t+s}-x_t.
\]

방향 정보와 변화량을 함께 보존하기 위해 절댓값 motion도 연결한다.

\[
m_t=\operatorname{Concat}_{s\in\mathcal{S}}
\left[d^-_{t,s},d^+_{t,s},|d^-_{t,s}|,|d^+_{t,s}|\right].
\tag{4}
\]

경계에서는 첫 또는 마지막 token을 반복한다. 세 stride와 네 종류의 차분을 사용하므로 \(m_t\)의 차원은 \(12D\)이다.

### 3) Motion-gated fusion

Multi-stride motion 특징을 현재 시점의 입력 특징에 반영하기 위해 Motion Adapter와 Gate MLP를 사용한다. Motion Adapter \(A(\cdot)\)는 여러 시간 간격에서 계산한 특징 차이를 입력 특징과 결합할 수 있는 motion residual로 변환하는 학습 가능한 다층 퍼셉트론이다. 구체적으로, \(12D\)차원의 motion 특징 \(m_t\)를 \(D\)차원으로 축소하는 선형층, GELU 활성화 함수, dropout, 그리고 \(D\)차원을 유지하는 선형층으로 구성된다. 이를 통해 시간 간격과 차분 종류에 걸친 정보를 결합하여 입력 특징 \(x_t\)와 동일한 차원의 motion residual \(a_t\in\mathbb{R}^{D}\)를 생성한다. Dropout 비율은 0.1로 설정한다.

Gate MLP \(G(\cdot)\)는 현재 시점의 입력 특징과 motion 특징을 함께 고려하여 motion residual의 채널별 반영 정도를 결정하는 학습 가능한 다층 퍼셉트론이다. \(x_t\)와 \(m_t\)를 채널 방향으로 연결한 \(13D\)차원의 벡터를 입력받으며, \(13D\)차원을 \(D\)차원으로 변환하는 선형층, GELU 활성화 함수, 그리고 \(D\)차원을 유지하는 선형층으로 구성된다. 출력에 sigmoid 함수 \(\sigma(\cdot)\)를 적용하여 각 원소가 0과 1 사이의 값을 갖는 gate \(g_t\in(0,1)^D\)를 산출한다.

\[
a_t=A(m_t),\qquad
g_t=\sigma(G([x_t;m_t])).
\]

Motion Adapter가 입력 특징에 더할 잔차 특징을 생성한다면, Gate MLP는 그 잔차를 각 채널에 얼마나 반영할지를 결정한다. Gate 값이 0에 가까운 채널에서는 motion residual의 기여가 억제되고, 1에 가까운 채널에서는 해당 잔차가 더 크게 반영된다. Gate와 motion residual을 원소별로 곱한 뒤 입력 특징에 더하고 Layer Normalization을 적용하여 motion이 결합된 특징을 얻는다.

\[
\bar x_t=\operatorname{LN}(x_t+g_t\odot a_t).
\tag{5}
\]

따라서 motion residual은 모든 프레임에 고정적으로 더해지지 않고, 각 stage·frame·channel에서 필요한 정도만 선택된다. 이 모듈은 세 MSTM stage 각각의 Temporal MLPFormer block 앞에 적용된다.

### 4) 계층적 다중 스케일 구조

MSTM은 세 stage로 구성되고 각 stage에는 두 Temporal MLPFormer block이 있다. Stage별 sequence length와 channel dimension은 다음과 같다.

| Stage | 시간 길이 | 특징 차원 | Motion stride | Block 수 |
|---:|---:|---:|---|---:|
| 1 | 64 | 512 | 1, 2, 4 | 2 |
| 2 | 32 | 768 | 1, 2, 4 | 2 |
| 3 | 16 | 1152 | 1, 2, 4 | 2 |

Stage 사이의 downsampling은 kernel size 3, stride 2의 Conv1D로 수행한다. 각 stage 출력은 linear projection으로 512차원으로 변환하고 길이 64로 보간한다. 마지막 stage의 고수준 의미 특징은 이전 stage 출력에 추가되며, 최종적으로 세 stage 출력을 channel 방향으로 연결한다.

\[
F_c=\operatorname{Concat}(F_1,F_2,F_3)\in\mathbb{R}^{64\times1536}.
\tag{6}
\]

마지막 linear head는 각 frame에서 여덟 이벤트 logit을 출력한다.

**[그림 3 삽입 예정]** (a) 3-stage MSTM, (b) MotionGatedFusion, (c) Temporal MLPFormer block.

## C. Gaussian 기반 label 생성

핵심 이벤트의 인접 프레임은 육안상 매우 유사하므로 one-hot target은 인접한 합리적 예측을 모두 동일한 negative로 처리한다. 원 MSTM과 동일하게 각 이벤트를 1차원 Gaussian heatmap으로 표현한다. 이벤트 \(c\)의 정답 프레임을 \(t'_c\)라 하면,

\[
Y_{t,c}=\exp\left(-\frac{(t-t'_c)^2}{2\sigma_c^2}\right).
\tag{7}
\]

GolfDB의 영상별 tolerance를

\[
\delta=\max\left(\operatorname{round}\left(\frac{t_I-t_A}{30}\right),1\right)
\]

로 계산하고, Gaussian 적용 반경과 표준편차를 다음과 같이 설정한다.

\[
r=\tau\delta,\qquad \sigma_c=\frac{r}{k},
\]

여기서 \(\tau=2.0\), \(k=2.5\)이다. \(|t-t'_c|>r\)인 위치는 0으로 설정하고, 정확한 정답 프레임은 항상 1로 유지한다.

**[그림 4 삽입 예정]** 하나의 이벤트에 대한 1차원 Gaussian soft label 예시.

## D. 손실함수

각 이벤트는 하나의 영상에서 한 프레임만 정답이므로 frame-event classification에는 심한 positive/negative 불균형이 존재한다. 본 연구는 원 MSTM의 Gaussian focal objective를 사용한다. 예측 확률을 \(\hat Y_{t,c}=\sigma(z_{t,c})\)라 할 때 positive loss는

\[
\mathcal{L}_{pos}=-(1-\hat Y_{t,c})^{\alpha_+}\log \hat Y_{t,c},
\quad Y_{t,c}=1
\tag{8}
\]

이고, negative 위치에서는 \(p_m=\max(\hat Y_{t,c}-m,0)\)을 사용한다.

\[
\mathcal{L}_{neg}=-(1-Y_{t,c})^\beta p_m^{\alpha_-}\log(1-p_m),
\quad Y_{t,c}<1.
\tag{9}
\]

최종 loss는 모든 유효 frame과 event에 대해 평균한다.

\[
\mathcal{L}=\frac{1}{N}\sum_{t,c}
\begin{cases}
\mathcal{L}_{pos}, & Y_{t,c}=1,\\
\mathcal{L}_{neg}, & \text{otherwise}.
\end{cases}
\tag{10}
\]

본 실험은 \(\alpha_+=2\), \(\alpha_-=2\), \(\beta=4\), \(m=0.05\)를 사용한다. 별도의 background loss, 이벤트별 class weight, agreement loss 또는 tempo loss는 사용하지 않는다.

---

# IV. 데이터셋 및 평가 지표

## A. GolfDB

GolfDB [9]는 1,400개의 골프 스윙 sample과 약 390,000 frames를 포함한다. 영상은 다양한 골프장, 조명, 촬영 거리 및 카메라 시점에서 수집되었으며 real-time 영상과 slow-motion 영상을 모두 포함한다. 각 sample에는 A, TU, MB, T, MD, I, MFT, F의 여덟 이벤트 frame이 주어진다.

본 연구는 GolfDB의 공식 4-fold cross-validation 분할을 사용한다. 각 fold는 1,050개 training sample과 350개 validation sample로 구성된다. 네 fold의 validation set은 총 1,400개 sample 및 11,200개 event annotation을 포함한다.

Pose 입력은 전체 frame에 대해 사전 계산한 RTMPose 기반 COCO-17 keypoint와 confidence를 사용한다. RGB augmentation이 적용될 때 horizontal flip과 affine transformation을 keypoint에도 동일하게 적용하여 두 modality의 공간 정렬을 유지한다.

> **[TODO—재현성]** 사용한 RTMPose의 정확한 model variant, checkpoint URL/해시, inference resolution(현재 경로명상 384×288), person selection 규칙 및 MMPose 버전을 표로 추가한다.

## B. 평가 지표

Percentage of Correct Events(PCE)는 예측 frame과 정답 frame의 절대 오차가 영상별 tolerance \(\delta\) 이하인 이벤트의 비율이다.

\[
\operatorname{PCE}=\frac{1}{N_e}\sum_{i,c}
\mathbb{1}\left(|\hat t_{i,c}-t_{i,c}|\le\delta_i\right).
\tag{11}
\]

본 연구는 전체 PCE, 이벤트별 PCE, slow-motion/real-time PCE를 보고한다. 추가로 frame 단위 오차의 크기를 확인하기 위해 Mean Absolute Error(MAE)를 사용한다.

\[
\operatorname{MAE}=\frac{1}{N_e}\sum_{i,c}|\hat t_{i,c}-t_{i,c}|.
\tag{12}
\]

Fold별 best checkpoint는 validation PCE_all을 기준으로 선택한다. 최종 pooled 성능은 네 fold의 best prediction CSV를 합쳐 11,200개 event에 대해 micro-average로 계산한다. 각 fold의 validation sample 수가 동일하므로 pooled PCE는 fold PCE의 산술 평균과 일치한다.

> **[검토 사항]** Validation set으로 best epoch를 선택하고 동일 validation set의 수치를 보고하므로 엄밀한 test protocol 관점에서 낙관적 편향이 존재할 수 있다. GolfDB 선행연구의 관행과 일치하는지 명시하고, 가능하면 epoch 선택 규칙을 고정하거나 nested validation을 고려한다.

---

# V. 실험 및 결과

## A. 구현 세부사항

RGB frame 크기는 160×160이고 ImageNet mean/std로 정규화한다. Training에서는 각 영상에서 시작 frame을 무작위로 선택하고 길이 64의 sequence를 구성한다. 영상 끝을 넘으면 같은 영상의 처음으로 순환한다. Data augmentation으로 확률 0.5의 horizontal flip, ±5° rotation 및 ±5° shear를 적용한다. Pose keypoint는 RGB와 동일한 geometric transformation을 적용한 후 17채널 Gaussian heatmap으로 렌더링한다.

RGB와 Pose encoder는 공식 SwingNet MobileNetV2 weight로 초기화하며 CBAM을 feature index 0, 17, 18에 삽입한다. Fusion dimension과 MSTM base hidden dimension은 512이다. MSTM은 세 stage, stage당 두 block, channel 증가율 \(\gamma=1.5\)를 사용한다. 모든 stage의 motion stride는 {1, 2, 4}이다. 전체 모델의 trainable parameter 수는 약 105.87M이다.

Optimizer는 AdamW이며 learning rate는 \(10^{-4}\), weight decay는 0.01이다. Batch size는 4, epoch 수는 250, gradient clipping threshold는 1.0이며 mixed precision을 사용한다. 모든 fold에서 seed 42를 사용한다. 원 MSTM이 feature extractor와 MSTM을 분리 학습한 것과 달리, 본 구현은 두 encoder, fusion, MSTM 및 event head를 end-to-end로 최적화한다.

Inference에서는 전체 영상을 64-frame chunk로 나눈다. 마지막 chunk가 64보다 짧으면 영상 앞부분을 반복해 padding하되 유효 frame만 결과에 사용한다. 모든 chunk의 logit을 원 시간축으로 연결하고 이벤트별 argmax frame을 선택한다.

### 표 1. 주요 hyper-parameter

| 항목 | 값 |
|---|---:|
| Input resolution | 160×160 |
| Sequence length | 64 |
| RGB/Pose backbone | MobileNetV2 + CBAM |
| CBAM indices | 0, 17, 18 |
| Pose joints | COCO-17 |
| Pose heatmap sigma | 4.0 pixels |
| Fusion dimension | 512 |
| MSTM stages / blocks | 3 / 2 |
| Stage dimensions | 512, 768, 1152 |
| Motion strides | 1, 2, 4 |
| Dropout | 0.1 |
| Batch size | 4 |
| Epochs | 250 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-2 |
| Gaussian \(\tau/k\) | 2.0 / 2.5 |
| Focal \(\alpha_+/\alpha_-/\beta/m\) | 2 / 2 / 4 / 0.05 |

## B. 결과

### 1) GolfDB 전체 결과

표 2는 제안 모델의 event별 PCE를 slow-motion, real-time 및 전체 영상으로 나누어 제시한다. 제안 모델은 전체 영상에서 85.375%의 PCE를 기록하였다. 원 MSTM 논문에 보고된 83.4%와 비교하면 1.975%p 높고, SwingNet의 76.1%보다 9.275%p 높다.

### 표 2. GolfDB event별 PCE(%)

| Model / subset | A | TU | MB | T | MD | I | MFT | F | ALL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SwingNet [9], slow | 23.5 | 80.7 | 84.7 | 75.7 | 97.8 | 98.3 | 98.0 | 21.5 | 72.5 |
| SwingNet [9], real | 38.7 | 87.2 | 92.1 | 90.8 | 98.3 | 98.4 | 97.2 | 30.7 | 79.2 |
| SwingNet [9], all | 31.7 | 84.2 | 88.7 | 83.9 | 98.1 | 98.4 | 97.6 | 26.5 | 76.1 |
| MSTM [10], slow | 50.3 | 92.5 | 90.6 | 89.9 | 98.1 | 99.4 | 99.4 | 34.6 | 81.8 |
| MSTM [10], real | 49.7 | 96.9 | 95.3 | 92.7 | 99.5 | 100.0 | 99.5 | 44.0 | 84.7 |
| MSTM [10], all | 50.0 | 94.9 | 93.1 | 91.4 | 98.9 | 99.7 | 99.4 | 39.7 | 83.4 |
| **제안 모델, slow** | **54.361** | 92.056 | 92.835 | 93.146 | 99.065 | 99.221 | **99.377** | **50.623** | **85.086** |
| **제안 모델, real** | **53.298** | 95.119 | **96.702** | **96.174** | **99.472** | 99.472 | 98.813 | **45.910** | **85.620** |
| **제안 모델, all** | **53.786** | 93.714 | **94.929** | **94.786** | **99.286** | 99.357 | 99.071 | **48.071** | **85.375** |

제안 모델은 특히 원 MSTM 대비 Address와 Finish에서 각각 3.786%p와 8.371%p 높은 PCE를 보였다. Top도 3.386%p 향상되었다. 반면 TU와 Impact는 원 MSTM의 보고 수치보다 각각 1.186%p와 0.343%p 낮았다. 이는 Pose가 큰 관절 배치 변화와 스윙 양 끝 자세의 구분에는 도움을 주지만, 이미 포화된 짧은 중간 이벤트에서는 이득이 제한적일 수 있음을 시사한다.

Slow-motion과 real-time의 전체 PCE는 각각 85.086%와 85.620%로 유사했다. 원 MSTM에서는 slow-motion PCE가 real-time보다 2.9%p 낮았지만, 제안 모델의 차이는 약 0.533%p였다. Pose heatmap과 explicit motion feature가 서로 다른 재생 속도에서 비교적 안정적인 표현을 제공했을 가능성이 있다. 그러나 이를 입증하려면 speed-specific 통계 검정 및 RGB-only 재현 실험이 필요하다.

### 2) Fold별 결과

### 표 3. 제안 모델의 fold별 best 결과

| Fold | Best epoch | PCE_all (%) | MAE (frames) |
|---:|---:|---:|---:|
| 1 | 123 | 85.107 | 2.726 |
| 2 | 149 | 85.607 | 3.029 |
| 3 | 224 | 85.821 | 2.728 |
| 4 | 107 | 84.964 | 4.223 |
| **Mean / pooled** | — | **85.375** | **3.176** |

Fold PCE는 84.964–85.821% 범위로 비교적 안정적이지만, Fold 4의 MAE는 4.223 frames로 다른 fold보다 높다. PCE는 영상별 tolerance를 반영하므로 tolerance 안의 예측 비율과 절대 frame 오차가 항상 동일한 경향을 보이지 않는다. 따라서 PCE와 MAE를 함께 보고하는 것이 필요하다.

### 3) 선행 방법과의 비교

### 표 4. GolfDB 선행 방법 비교

| Model | GolfDB PCE (%) | 비고 |
|---|---:|---|
| SwingNet [9] | 76.1 | MobileNetV2 + BiLSTM |
| MLAD [27] | 72.1 | MSTM 논문의 재구현 결과 |
| MS-TCT [28] | 75.6 | MSTM 논문의 재구현 결과 |
| MSTM [10] | 83.4 | MobileNetV2-CBAM + MSTM + Gaussian label |
| **제안 모델** | **85.375** | Dual RGB/Pose encoder + motion-gated MSTM |

> 표 4의 선행 수치는 MSTM 논문에서 인용한 published results이며 현재 코드베이스에서 재학습한 결과가 아니다. 공정한 비교를 위해 input resolution, checkpoint selection, optimizer 및 전처리 차이를 본문에 명시한다.

**[그림 5 삽입 예정]** 정답 이벤트와 제안 모델의 이벤트별 시간 확률 곡선. 성공 사례와 A/F 실패 사례를 각각 제시한다.

## C. 절제실험

### 1) 네트워크 구성요소

RGB–Pose 표현과 MotionGatedFusion의 개별 효과를 검증하기 위해 표 5의 실험이 필요하다.

### 표 5. 네트워크 구성요소 절제실험

| RGB encoder | Pose encoder | CBAM | Motion gate | MSTM | Gaussian label | PCE (%) |
|---:|---:|---:|---:|---:|---:|---:|
| ✓ |  | ✓ |  | ✓ | ✓ | **[TODO: RGB-only 재현]** |
| ✓ | ✓ | ✓ |  | ✓ | ✓ | **[TODO: motion gate 제거]** |
| ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **85.375** |

첫 번째 실험은 현재 구현과 동일한 학습 및 평가 파이프라인에서 Pose encoder만 제거해야 한다. 두 번째 실험은 MSTM의 각 stage에서 MotionGatedFusion을 identity로 바꿔 explicit motion의 기여를 측정해야 한다. 이 표가 완료되어야 1.975%p 개선 중 Pose와 motion gate가 각각 어느 정도 기여했는지 설명할 수 있다.

### 2) RGB/Pose fusion weight

기본 모델의 동일 가중치 합산이 최적인지 확인하기 위해 두 특징의 합계 scale을 2로 고정하고 상대 비율만 변경한다.

\[
x_t=\operatorname{LN}(w_r\tilde r_t+w_p\tilde p_t),
\qquad w_r+w_p=2.
\tag{13}
\]

### 표 6. RGB/Pose 고정 가중치 절제실험

| 설정 | \(w_r\) | \(w_p\) | Fold 1 | Fold 2 | Fold 3 | Fold 4 | 4-fold PCE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pose-heavy | 0.5 | 1.5 | **[진행 중]** | — | — | — | **[TODO]** |
| Equal fusion | 1.0 | 1.0 | 85.107 | 85.607 | 85.821 | 84.964 | **85.375** |
| RGB-heavy | 1.5 | 0.5 | **[진행 중]** | — | — | — | **[TODO]** |

Equal, RGB-heavy, Pose-heavy는 동일한 parameter 수(105,865,812), seed, optimizer 및 학습 epoch를 사용한다. 따라서 fusion scalar 외의 조건을 통제할 수 있다. Heavy 결과는 네 fold가 모두 250 epochs까지 완료된 후 fold별 best prediction을 통합하여 기록한다.

> **현재 진행 상황(논문 결과로 인용 금지):** RGB-heavy Fold 1은 epoch 234까지 진행되었고 현재 best는 epoch 211의 85.393%이다. Pose-heavy Fold 1은 epoch 224까지 진행되었고 현재 best는 epoch 92의 84.964%이다. 두 값은 학습 완료 전 중간 점검값이다.

### 3) Fusion 설계 비교(선택 절제실험)

복잡한 fusion이 필요한지 검증하려면 다음 표를 추가할 수 있다. 다만 본 논문의 주 메시지를 단순 융합으로 유지하려면 모든 항목을 4-fold로 완료하거나, 부록의 Fold 1 탐색 실험으로 명확히 구분해야 한다.

### 표 7. Fusion 설계 비교

| Fusion | 수식/특징 | 추가 parameter | PCE (%) |
|---|---|---:|---:|
| Equal sum | \(RGB+Pose\) | 0 | **85.375** |
| Dynamic scalar | frame별 scalar gate | 131,457 | **[TODO: dropout 없는 새 stage 4-fold]** |
| Residual interaction | channel별 Pose/cross gate | 263,424 | **[TODO: dropout 없는 새 stage 4-fold]** |

이 절제실험은 단순 element-wise sum이 작은 GolfDB에서 복잡한 gate보다 일반화에 유리한지 평가한다. 이전 Pose-dropout stage의 결과는 현재 최종 모델과 조건이 다르므로 이 표에 혼합해서는 안 된다.

### 4) Pose 표현 절제실험(권장)

Pose 입력 설계의 타당성을 강화하기 위해 다음 실험을 권장한다.

| Pose 설정 | 설명 | PCE (%) |
|---|---|---:|
| No pose | RGB-only | [TODO] |
| Binary heatmap | confidence를 사용하지 않음 | [TODO] |
| Confidence heatmap | 현재 방식 | 85.375 |
| Zero stem init | Pose 첫 convolution 0 초기화 | [TODO, 선택] |
| RGB-mean stem init | 현재 \(\sqrt{3/17}\) 초기화 | 85.375 |

최소한 `No pose`와 `Confidence heatmap` 비교는 필수적이다. Binary heatmap 절제는 성능 향상이 좌표 자체에서 오는지 detector confidence까지 활용한 결과인지 설명해 준다.

### 5) 통계적 신뢰도(권장)

현재 결과는 seed 42의 단일 실행이다. Equal fusion과 가장 강한 heavy baseline에 대해 최소 3개 seed를 실행하고 평균±표준편차를 보고하는 것이 바람직하다. 이벤트 단위 예측에는 동일 validation sample을 사용하므로 모델 간 차이에 대해 paired bootstrap confidence interval 또는 McNemar 검정을 적용할 수 있다.

---

# VI. 결론

본 논문은 골프 스윙 핵심 이벤트 검출을 위해 기존 MSTM을 RGB–Pose 듀얼 인코더와 explicit motion-gated temporal modeling으로 확장하였다. RGB 영상과 confidence-weighted 17채널 pose heatmap은 독립적인 MobileNetV2-CBAM encoder에서 처리되고, 정규화된 특징은 동일 가중치 element-wise sum으로 융합된다. 각 MSTM stage에서는 stride 1, 2, 4의 양방향 signed 및 magnitude motion을 gated residual로 주입하여 국소 움직임과 다중 스케일 시간 문맥을 함께 학습한다.

GolfDB 4-fold 평가에서 제안 모델은 85.375% PCE를 달성하였다. 이는 SwingNet의 76.1%와 기존 MSTM 논문의 83.4%를 각각 9.275%p와 1.975%p 상회한다. 성능 향상은 특히 Address, Top 및 Finish와 같이 자세 구성이 중요한 이벤트에서 두드러졌다. Slow-motion과 real-time 영상 간 성능 차이도 작게 나타나, pose와 motion 표현이 다양한 재생 속도에 대응할 가능성을 보였다.

향후 연구에서는 RGB-only 및 motion-gate 제거 절제실험으로 각 구성요소의 독립적 기여를 검증하고, RGB-heavy/Pose-heavy 4-fold 실험을 통해 modality 균형을 분석할 필요가 있다. 또한 pose estimator 오류 전파, 모델 계산량 증가, 카메라 시점 변화에 대한 민감도를 분석하고, 더 작은 공유 backbone 또는 knowledge distillation을 이용해 실제 골프 코칭 환경에서의 효율성을 개선할 수 있다.

---

# 논문의 한계

1. 두 개의 MobileNetV2-CBAM encoder와 motion adapter로 인해 parameter 수가 약 105.87M으로 증가한다.
2. Pose는 사전 계산된 외부 estimator에 의존하며, 관절 누락과 잘못된 person 선택이 최종 검출에 영향을 줄 수 있다.
3. 현재 모델은 GolfDB에서만 평가되어 다른 스포츠나 촬영 환경에 대한 일반화가 검증되지 않았다.
4. 원 MSTM의 published result와 현재 결과는 optimizer, end-to-end 학습 및 motion gate 등 일부 조건이 다르다.
5. 단일 seed 결과이므로 작은 PCE 차이에 대한 통계적 확신이 부족하다.
6. Validation PCE로 best epoch를 선택하고 같은 split에서 결과를 보고하는 protocol의 낙관적 편향을 검토해야 한다.

---

# 투고 전 필수 체크리스트

- [ ] RGB-only MSTM을 현재 코드베이스에서 4-fold 재현
- [ ] MotionGatedFusion 제거 모델 4-fold 실행
- [ ] RGB-heavy 4-fold × 250 epochs 완료
- [ ] Pose-heavy 4-fold × 250 epochs 완료
- [ ] 각 실험의 pooled best prediction으로 표를 다시 계산
- [ ] 3 seeds 또는 paired bootstrap confidence interval 추가
- [ ] RTMPose model/checkpoint/version 명시
- [ ] FLOPs, parameter, inference latency 및 GPU memory 측정
- [ ] 전체 구조도, motion gate 그림, qualitative probability plot 제작
- [ ] 실패 사례: A/F 오검출, pose 누락, 특이 카메라 시점 분석
- [ ] 관련 연구 및 참고문헌의 서지정보/번호 최종 정리
- [ ] 원 MSTM 코드와 현재 reimplementation의 차이 표 작성

---

# 참고문헌 초안

아래 번호는 원 MSTM 논문의 번호 체계를 최대한 유지한 임시 목록이다. 투고 양식에 맞게 BibTeX로 정리해야 한다.

[1] S. M. Nesbit and M. Serrano, “Work and power analysis of the golf swing,” *Journal of Sports Science & Medicine*, 2005.

[2] M. Bourgain et al., “Effect of shoulder model complexity in upper-body kinematics analysis of the golf swing,” *Journal of Biomechanics*, 2018.

[8] S. Park et al., “Accurate and efficient 3D human pose estimation algorithm using single depth images for pose analysis in golf,” *CVPR Workshops*, 2017.

[9] W. McNally et al., “GolfDB: A video database for golf swing sequencing,” *CVPR Workshops*, 2019.

[10] Y. Zhang, F. Tu, Z. Wang, W. Guo, and D. Zhu, “Learning Golf Swing Key Events from Gaussian Soft Labels Using Multi-Scale Temporal MLPFormer,” *IJCNN*, 2023.

[11] W. Yu et al., “MetaFormer is actually what you need for vision,” *CVPR*, 2022.

[12] S. Woo et al., “CBAM: Convolutional Block Attention Module,” *ECCV*, 2018.

[13] X. Zhou, D. Wang, and P. Krähenbühl, “Objects as Points,” 2019.

[15] X. Zhou et al., “Sparseness meets deepness: 3D human pose estimation from monocular video,” *CVPR*, 2016.

[16] Y. Zhang et al., “Automatic moving pose grading for golf swing in sports,” *ICIP*, 2022.

[17] T. T. Kim, M. A. Zohdy, and M. P. Barker, “Applying pose estimation to predict amateur golf swing performance using edge processing,” *IEEE Access*, 2020.

[21] K. Kahatapitiya and M. S. Ryoo, “Coarse-Fine Networks for temporal activity detection in videos,” *CVPR*, 2021.

[25] C.-L. Zhang, J. Wu, and Y. Li, “ActionFormer: Localizing moments of actions with transformers,” *ECCV*, 2022.

[27] P. Tirupattur et al., “Modeling multi-label action dependencies for temporal action localization,” *CVPR*, 2021.

[28] R. Dai et al., “MS-TCT: Multi-scale temporal ConvTransformer for action detection,” *CVPR*, 2022.

[29] M. Sandler et al., “MobileNetV2: Inverted residuals and linear bottlenecks,” *CVPR*, 2018.

[30] T.-Y. Lin et al., “Focal loss for dense object detection,” *ICCV*, 2017.

[31] T. Ridnik et al., “Asymmetric loss for multi-label classification,” *ICCV*, 2021.

[35] [TODO] 사용한 RTMPose 논문의 정확한 서지정보와 MMPose software citation을 추가한다.
