# \[EP1\][Forecasting Sticker Sales](https://www.kaggle.com/competitions/playground-series-s5e1)

오랜만에 나온 시계열 데이터입니다. 상점별, 국가별 상품의 판매량을 맞추는 문제입니다. 

300위 정도했는데요, 시계열 문제는 아직 배울 것이 많습니다.

[https://www.kaggle.com/competitions/playground-series-s5e1/discussion/560629](1위 솔루션)

대략의 내용은 저의 접근법과 유사하나, 하나 차이가 나는 것은 판매량이 증가하는 추세르 적용하게 차이가 나고 있네요. 

판매량은 상품에 따라 다른 주기성을 지니고 있고, 상점별 국가별 다른 점유율을 지니가 있는게 특징입니다. 

이를 위해 EDA가 필요하고, 국가별 연도별 GDP와 판매량과 비례하는 특징을 지니고 있는데, GDP를 외부 데이터를 통해 했고, 

또한 국가별 기념일을 외부에서 가져와서 활용하는 것을 Kaggler들을 통해 얻어 왔습니다. 

MAPE는 대상값의 크기를 대상값과 예측값의 차이의 절대값을 나누어 평균을 냅니다.

따라서 대상값이 클수록 MAPE 대상값과 예측값의 오차에 덜 민감하게, 반대로 작은 값은 민감하게 작용합니다.

이점에 착안하여 가장 직관적으로 예측할 수 있는 예측값을 국가별, 상점별 상품별 대상값의 평균을 만들어 대상값에 나누어 

데이터 포인트가 지니는 예측값의 민감도를 균일하게 만들어 보다 효과적인 학습이 되도록하는 것이 효과가 컸습니다. 


**Lesson Learned**

1. 하나의 Step만으로 Wrangling과 Machine Learning을 끝내는 게 아니라 여러 단계로 솔루션을 고도화하는 단계별 진행의 필요성을 느꼈습니다.

후속 과제는 Wrangling & Machine Learning으로 나누는 게 아니라, 모든 단계를 포함하도록 하여 일단락 짓고, 다음 개선 시도를 새로운 노트북에 작성하는 구성이

더욱 효과적으로 문제에 접근할 수 있겠다고 생각이 듭니다.

2. 외부 데이터의 활용

기본적인 외부 데이터를 활용하는 사례였는데요. 이런 시도를 다른 과제를 할 때 구상해보는 것을 생각해볼 수 있는 과제였습니다.

# \[EP2\][Backpack Prediction Challenge](https://www.kaggle.com/competitions/playground-series-s5e2)

1. 이번에는 여러 단계에 걸쳐 노트를 나누어 과제를 진행해 보았습니다. 아이디어를 추가할 때마다 단계를 늘려 가며 효과성을 살폈습니다.

기존에 덧붙히며 하는 것보다, 여러 아이디어를 작은 단위로 가볍게 빌드해 나갈 수 있고, 분석 방향을 쉽게 수정할 수 있어 솔루션을 보다 

효과적으로 빌드업하는 과정이 원할해졌습니다. 

2. cuml이라는 sklearn과 유사한 기능들을 GPU 버젼으로 구성한 ML 라이브러리 입니다. 이 뿐만 아니라 cuDF cuda DataFrame의 약자인데요, 

pandas의 GPU 버젼이라고 합니다. 설치가 복잡할 것 같았지만, 생각외로 간편하게 할 수 있습니다. 

[cuml 설치](https://docs.rapids.ai/install/#selector) 에서는 환경을 설정을 하면 적합한 설치 명령을 만들어주는데요, Linux와 WSL 2 

두 개의 환경에서 설치와 사용을 해보았는데요, 별 문제없이 사용이 가능했습니다. 

이번에는 Target Encoding을 하는데 살짝 사용해 봤지만, 

GPU를 사용하니 확실히 빠르긴 합니다.

용량이 큰 데이터를 만나면 더 적극 활용해 보려고 합니다.


3. 이번에 주안점을 둔 방안은 변수의 생성 과정의 특성을 살펴서 모델을 만들어 봤습니다.

이번 과제에서 Target을 맞추는 데 중요한 변수는 Weight Capacity (kg) 변수라고 판단했는데요,

연속형 변수임에도 범주형 변수 인코딩 기법인 Target Encoding이 효과적이 었습니다. 

효과가 좋은 이유를 변수의 생성상 특징에서 찾았는데요, 이 데이터는 인공적으로 만들어진 데이터셋을 CT-GAN으로 또 다시 인공적으로 만들었는데요.

Weight Capacity (kg)는 원래 분포에서 랜덤 노이즈를 가했다는 설명이었고, 이점과 Target Encoding이 잘 작동하는 이유를 시각화를 통해 분석해봤는데요, 

저빈도 변수를 가장 유사한 고빈도 변수에 통합을 시키면 떨어지는 조금이라도 바꾸면 값이 크게 떨어지는 점과, 

그래도 미세하게 Weight Capacity (kg) 와 Target의 상관도는 다른 변수대비 높다는 점에서,  범주형 변수의 성질은 동일한 Weight Capacity (kg)에는 동일한 

노이즈가 적용 됐을 가능성이 높다고 판단하여 이러한 특징을 살려 솔루션을 구성했습니다. 

Weight Capacity (kg)를 Target Encoding 변환을 사용한 모델과 사용하지 않은 두 개의 모델을 만들었습니다.

모델을 Target Encoder가 잘 동작하는 케이스인 train에 Weight Capacity (kg)가 등장하면 하나라도 나온 등장한 케이스와 결측이 없고, 값에 한정이 가해지지 않는 

케이스는 Target Encoding을 사용한 모델로

그렇지 않은 모델은 Target Encoder를 사용하지 않는 모델로 예측 결과를 뽑아 냈습니다. 

이 접근 방법은 단일 모델을 사용했을 때 대비 뚜렷한 효과를 보였지만 

검증 결과와 Score와는 상응하는 결과는 얻지 못했습니다.

아쉬운 면이 있는 상태에서 종료하고, Playground가 아닌 실제 Competition을 참가하고자 여기서 마무리합니다.

# \[EP3\][Binary Prediction with a Rainfall Dataset](https://www.kaggle.com/competitions/playground-series-s5e3)

강수 여부를 예측하는 이진 분류의 문제이고, 데이터의 순서가 시간순으로 되어 있는 특징을 지닌 데이터 입니다.

연도에 따른 GroupKFold, StratifiedKFold를 쓸 지 상황상으로는 GroupKFold가 적합하지만,

실험적으로 판단해보기로 했습니다 

따로 Train 셋 내에서 검증 방법을 평가하기 위한 데이터셋을 떼어 내서 GroupKFold와 StratifiedKFold의 검증 결과를 비교해 

봤을 때, StratifiedKFold가 평가 결과와 유사하게 나와 StratifiedKFold를 사용했지만, 결과상으로는 좋지 않은 듯합니다.

데이터셋이 작고, 특히 평가 데이터 셋이 작았기 때문에 Leader Board Probing 기법을 사용하여 Leader Board 셋의 정답을 

알 수 있었고, 이 기법이 Cheating이라고 생각은 했지만 나름 체계성을 가지고 있어, 보게 되었는데요. 

이 Competition에서의 지표가 ROC AUC이고 순위 기반의 지표 였고, 여러 사람들의 제출결과를 가지고, 

조합 최적화 기법(Combinatorial Optimization)을 가지고 정답을 맞춰내는 기법에서, 조합 최적적화를 실제로 사용한

케이스를 본 적이 없었던 나로써는 기발하게 느껴졌습니다.

[LB probing (Hitchhiker version)](https://www.kaggle.com/competitions/playground-series-s5e3/discussion/568865)

에 있습니다.

이후 데이터셋이 작기 때문에 전진 선택과 후진 제거를 사용하여 20개 가량의 모델을 만들어 보팅 앙상블을 사용하여 결과를 뽑아내어

제출했지만 5-Fold Cross 검증시 상위보다 좋은 ROC-AUC를 보였기는 헀지만, 기대 이하의 성적을 받아 실망스럽긴 합니다.

이번에 주요 접근 포인트는 데이터 수가 적은 케이스여서 Feature Selection 방법과 Feature Discovery 기법을 시도해보았습니다. 

상위 솔루션보다 다른 점을 찾는 다면 GroupKFold를 사용한 점인데, StratifiedKFold로 결정하는데 방법이 문제라고 판단은 들지 않기 때문에

딱히 결과는 기대에 못 미쳤지만 이 컴피티션에서 잘못했다고 생각을 들지 않습니다.

Feature Selection과 Discovery 방법에 대해서 리서치 해볼수 있는 좋은 계기 였습니다.

그리고, 이번에는 짧은 시간이지만 실험을 상당히 많이 했는데요, 실험 결과의 관리의 체계성이 중요하다라는 것을 알게 되었어요.

실험에 이름을 정하고, 주요 내용을 반영하는 이름을 규칙적으로 만들어주면 결과를 분석해나가는 데 유용하다.

나아가, 진행했던 실험결과 자체의 의미성을 되새기게 했습니다. 실험의 자산화를 하는 것을 생각하게 했습니다. 예전 Netflix Competition 

1위의 솔루션을 확인했는데 약 500 페이지 가량의 자신들이 사용했던 앙상블 모델을 빼곡하게 정리한 PDF 문서 였는데,

당시에는 뭐지? 라는 생각이 들었는데요. 이제서야 쬐금 이 사람들이 왜 이 문서를 만들고 의미가 무엇이다라는 게 감이 옵니다.

Machine Learning도 실험 집약적인 분야고 실험을 통해서 많이 발견을 합니다.

다음 컴피티션에서는 일단 이름 부터 체계적으로 실험의 이름부터 체계적으로 칭하자 부터 시작해보려 합니다.
