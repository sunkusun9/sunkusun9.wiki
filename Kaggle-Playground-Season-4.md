Kaggle에서 데이터 분석을 배우는 사람들을 위해 시리즈로 제공하는 학습 및 연습 공간입니다.

부담없이 다양한 방법을 시도해볼수 있고, 다른 Kaggler들의 접근 방법들을 알아 볼 수 있는 공간입니다.

연습했던 사항을 정리해봅니다.

## 4. [Regression with an Abalone Dataset](https://www.kaggle.com/competitions/playground-series-s4e4)

UCI Repository에 있는 Abalone 데이터셋을 모티브로 만들어진 competition 입니다. 

반복적인 실험을 기록할 수 있는 루틴을 연구하기 시작했습니다. 

Kaggle competition을 통해 데이터 처리 과정을 효율화하기 위한 루틴과,

Stacking 기반의 모델을 빠르고 효율적으로 만들어 가기 위한 연구를 해나갈 예정입니다.

**Lesson Learned**

- Kaggle에서 랭킹이 처지면 분석 노트를 처다보지도 않고 닫아 버리고 잊었지만, 처음으로 왜 처참한 점수를 받게 된지를 처음으로 분석하기 시작했고, 중요한 깨달음을 얻게 됐습니다. ← 내 부족함을 받아 들이기 시작하면 기존에 볼 수 없는 것을 볼 수 있지 않을 까... 

- Public Score는 낮았지만, 검증의 결과가 다른 사람들에 비해 월등하게 잘 나와서 Private는 잘 나올 것이라고 기대했지만... 낮은 점수를 받았습니다. 

주원인: Regression 모델에서 제대로 된 예측이 어려운 데이터들을 제거하여 교차 검증 상에서는 성능이 좋았지만 실제로는 나쁜 성능을 나타내게 했습니다.

진단 및 고찰: 교차 검증 시 학습데이터에서만 예측이 어려운 데이터를 제거했기 때문에 문제는 되지 않으리라 생각하여 원인이 무엇인가를 알기 위해 다음과 같이 진단헀습니다.

검증 과정에 문제가 있는지를 파악하기 위해 주어진 학습 데이터를 7:3으로 나누어, 자체 학습 데이터와 자체 평가 데이터를 만들어

자체 학습 데이터로 똑같은 방법으로 모델을 만들어 자체 평가 데이터로 결과를 살펴본 결과, 

예측이 어려운 데이터를 노이즈로 간주한 부분에서 지나치게 많이 데이터를 제거했음을 알 수 있었습니다. 

데이터셋의 구성을 너무 많이 바꿔, CV 상의 학습 내용과 전체 train 셋에 대한 학습의 내용의 차이가 커서,

CV 상의 결과가 일반성을 잃게 되었다는 것을 알 수 있었습니다. 


## 5. [Regression with a Flood Prediction Dataset](https://www.kaggle.com/competitions/playground-series-s4e5)

홍수가 일어날 확률을 맞추는 Regression 과제 였습니다. 11위에 랭킹 되었습니다.

주요 접근법은 피쳐 엔지니어링이고, 전체 입력 변수는 정수의 동일한 형태의 푸아종 분포와 유사한 경향을 보이고 있어, 이에 사용하는 속성 공학

행단위 분위수 속성, 행단위 왜도 첨도를 구사했습니다. 

모든 변수의 합과 대상 변수는 높은 상관성을 보이며 대상 변수를 나타낼 수 있는 키속성이였고

이 합은 또한 정수이지만, 이 값에 따른 변수의 경향성은 차이가 커서 이를 범주형 변수로 취급한 기법에서 효과를 얻을 수가 있었습니다. (My Idea)

그리고, 이 값별로 경향성이 다름이 파악되었고 값별로 LightGBM 모델을 Early Stopping 기법을 이용하여 적정 수준의 fit이 되도록 모델을 만들어 

예측에 활용해보았습니다. 평가 단계에서는 효과를 꽤 봤지만, 실제 예측 단계에서는 성능이 떨어졌습니다. 아무래도 검증시에 만들어낸 결과와

Stacking의 베이스 모델을 만드는데 있어서 격차가 이슈라고 생각이 되고, 이를 줄여 실제 성능 향상을 가져올 수 있는 방법을 리서치해볼만 합니다.

그리고, 잔차가 선형적이 규칙을 나타내는 현상을 기반으로 속성 공학을 추가로 했으면 제곱의 합 또한 효과를 보았습니다. (My Idea)

분석 과정에서 시간이 걸리는 시각화와 결과 추출 과정을 cache를 이용하여 저장하는 기법을 통한 분석 시간을 절약하고 효율화 할 수 있었습니다. 

sgml에 루틴을 추가하여 분석에 적극활용할만한 요소입니다.

**Lesson Learned**

Kaggle에서 다른 분석가들의 결과를 제작한 모델과 Blending하는 시도를 시작했으며, 

분석가들의 솔루션의 정합성을 살펴 높다고 생각되는 것을 골라내었고, Blending하여 보다 좋은 성적을 얻을 수 있었습니다.

솔루션을 바라보는 안목을 학습할 수 있었음과 동시에

다른 이들의 분석을 존중하며 받아들이고

더 나은 아이디어를 도출하는데 분석의 역량을 집중하는 마인드셋는

분석가로서 기량을 닦아가기 위한 자세이지 않을까 합니다.

1위 했던 사람의 루틴은 Boosting 모델의 interaction 수준을 달리하여 여러 개의 Boosting 모델을 만드는 접근법을 사용했는데요, 

이전에 제가 S4E4에서 구사했던 방법과 유사함을 알 수 있었는데요. 왜 이번에 이런 시도를 하지 않았는지...

## 6. [Classification with an Academic Success Dataset](https://www.kaggle.com/competitions/playground-series-s4e6)

마감일이 지난 상태에서 EP8과 함께 진행을 했습니다. 

이 과제는 범주형 변수의 정리작업이 필요했었는데요. 

이 과제 또한 전처리 루틴을 sklearn의 TransformMixin에 맞춰서 변경하는 처리 루틴의 변경을 중점으로 진행했습니다. 

상당히 복잡한 루틴에도 이 방법을 접목시키는 데 효과적이었습니다. 

이로써 Machine Learning과 전처리의 효율성을 상당히 개선했다고 생각이 듭니다. 과제를 수행함에 있어 구현의 효율성을 확보하여, 

좀 더 다양한 시도를 할 수 있으리라 생각이 듭니다. 

다음 시도에서는 시각화 루틴을 정리하여 더 간결하고 심플한 노트를 빌드업하는 시도를 통해 효과성을 높혀 보는 시도를 해보고, 

실험을 체계적으로 시도하는 것을 구상해보는 것도 시도할 예정입니다.  멀티태스킹을 여러 모로 시도하고 있는데요. 이에 도움이 되리라 생각됩니다.


## 7. [Binary Classification of Insurance Cross Selling](https://www.kaggle.com/competitions/playground-series-s4e7)

이번 Competition은 다른 일정이 너무 많아 제출을 하지 못하고 끝난후에 이번 과제에서 연구를 한 내용을 정리해봅니다.

이번 Competition에서 눈에 띤 점은, Catboost가 LightGBM, XGBoost보다 월등히 좋은 결과를 보였다는 점인데요. 아무리 LightGBM을 

튜닝해도 Catboost의 성능을 내지는 못했습니다. 

그래서 Catboost의 어떤 점이 좋은 성능 보였는지 리서치를 해보았습니다.

Catboost는 내부적으로 범주형 변수를 다루는 기능이 있는데요, 

[Transforming categorical features to numerical features](https://catboost.ai/en/docs/concepts/algorithm-main-stages_cat-to-numberic)

에 기법이 잘 서술 되어 있습니다.

핵심을 짚어보면, One-hot-encoding 방식은 255개 범주값 이내에서만 작동을 하고, 그 이상이 되면 target 클래스 또는 연속형 값은 구간회여 

target과의 빈도수 기반의 target encoding으로 범주형 변수를 변환 시킵니다. 또한 여러 변수를 조합한 복합 속성을 만들어 target encoding을 

하도록 되었는데요. 이 복합 범주화 기능이 CatBoost가 다른 Boosting 보다 더 좋은 결과를 보여 주는 것으로 판단 됩니다. 

이점은 CatBoost에서 복합 범주화 기능을 비활성화 시키면 성능이 상당히 떨어진다는 점에서 이렇게 판단했습니다. 

이 문제를 연구하는 데에는 오랜 시간이 걸렸습니다. 다른 과제도 하면서 마무리 지려고 하닌 3개월의 시간이 흐른 것 같습니다.

데이터셋의 사이즈가 학습 데이터 1,200만개이고 평가 데이터는 800만개 였습니다. 큰 사이즈 데이터를 많이 다루어 보지는 않았고, 이를 다루기 위해 

작은 사이즈를 다루 었을 때와 다른 접근법이 필요했습니다. 모델의 사이즈가 크기 때문에 하나의 오브젝트로 다루기는 불가능하여, 기존의 ML 루틴들을

큰 사이즈의 문제도 다룰 수 있는 형태로 집중처리 방식을 개별 처리 방식으로 바꾸는 게 필요했습니다. 상위 권의 점수가 AUC가 0.897 대인데 , 0,895 중반으로 

마무리 하려고 합니다. 결과는 만족스럽지 않지만 상위권 솔루션은 70~80개의 모델을 스태킹한 것이고, 각각이 규모가 큰 모델이라 연산 자원을 많이 소모해야만 0.897 대를 뽑아 낼 수 있네요.

## 8. [Binary Prediction of Poisonous Mushrooms](https://www.kaggle.com/competitions/playground-series-s4e8)

이 과제에서는 [Matthews correlation coefficient](https://en.wikipedia.org/wiki/Phi_coefficient) 라는 지표를 사용했는데요 TP, TN 뿐만아니라  FP, FN 간의 균형이 맞아야 좋은 결과를 얻을 수 있습니다.

이 과제를 이미 끝난 다음에 해서 여기서 중점을 두었던 것은 데이터 분석과 Machine Learning 루틴을 가다듬는 목적으로 시도를 해보았습니다.

기존에 람다 함수 기반의 처리 루틴은 모두 폐기했습니다. Python lambda 함수 자체를 저장하려면, dill 이라는 패키지가 필요했는데, 여기에 버그가 있음을 발견을 했습니다.

Lambda 함수를 저장하는 것은 매우 유용한 기능이지만 보안에 이슈가 있어 꺼려지는 방법이긴합니다.

그래서, Lambda 함수를 저장하는 것고 dill을 사용하는 모든 기능을 폐기하게 되었고, 

sklearn Transformer 로 전처리 과정을 구현하게 사용했습니다.

다양한 시도를 명시적으로, 쉽고 깔끔하게 할 수 있어 기존 Lambda 함수에 비해 유연성은 잃어 버렸지만 체계성을 얻을 수 있었습니다. 

Score 상으로는 좋은 결과를 얻지는 못헀지만, Machine Learning 루틴을 더욱 정제 시켰다는 의미가 있습니다. 

여기서는 범주형 속성의 결합은 level-wise 기반의 Boosting 모델에서 성능 향상이 있을 가능성이 높다는 것입니다.

Depth-wise는 유연하게 Interaction을 반영할수 없는 level-wise는 Interaction을 좀 더 쉽게 반영하게 해주는 범주형 속성의 결합은 

level-wise에 더욱 도움이 되는 요소임을 확인할 수 있었습니다.

[1위 솔루션](https://www.kaggle.com/competitions/playground-series-s4e8/discussion/531823)은 80개의 모델의 OOF 결과와 [3위 솔루션](https://www.kaggle.com/competitions/playground-series-s4e8/discussion/523656)은 16 Fold Cross Validaition 으로 1000CPU을 사용하여 AutoGluon을 돌려 얻은 앙상블 모델이라고 합니다. 

## 9. [Regression of Used Car Prices](https://www.kaggle.com/competitions/playground-series-s4e9)

머신 러닝 루틴을 가다듬기 위해서, 뒤 늦게 참가해봤습니다. 

범주형 변수의 정리작업이 필요했습니다. 이를 통해 미세하게 성능을 향상시킬 수 있었습니다.

데이터셋이 그리 크지 않아, 여러 개의 XGB, CB, NN, LGB 여러 모델을 퀵하게 만들 수 있었습니다. 

Neural Network를 한 동안 사용하지 않아,  NN을 사용해보았고, 전체적으로 많이 편해졌지만

범주형 변수를 처리함에 있어 조금 더 편하게 접근할 수 있는 여지가 보입니다. 

XGB의 categorical feature를 XGB에서 처리하게 끔하는 루틴 테스트를 마쳤습니다. 더 편하게 쓸 수 있을 듯합니다.

[1위](https://www.kaggle.com/competitions/playground-series-s4e9/discussion/537052)가 작성한 솔루션은 매우 어설펐습니다. 이 Competition에서의 핵심은 앙상블이었는데, 

아무리 봐도 다른 솔루션을 블렌딩하다가 운좋게 1위를 한 걸로 밖에 해석이 안됩니다.

[2위](https://www.kaggle.com/competitions/playground-series-s4e9/discussion/537349) 는 차라리 다른 사람 솔루션을 가지고 Blending 했다고 했다고 하고 

[3위](https://www.kaggle.com/competitions/playground-series-s4e9/discussion/537029) 는 10여명의 사람의 솔루션을 앙상블했다고 합니다.

