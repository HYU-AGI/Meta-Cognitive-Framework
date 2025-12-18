# AGI 발현을 위한 Self-Evolver에 대한 연구 개발 내용 4종 Github 공개
## Meta-Cognitive-Framework
메타인지적 순환 구조 통합 프레임워크 구조

이 저장소는 프롬프팅 Planner, Verifier, Self-Evolver를 통합한 프레임워크입니다.  
사용자의 입력 프롬프트에 대해, 스스로
1) 어떤 전략으로 프롬프트를 보강할지 계획하고(Planner),
2) 생성 결과를 다양한 기준으로 평가한 뒤(Verifier),
3) 그 평가를 바탕으로 지속적으로 자기강화(Self-Evolving)하는
end-to-end 파이프라인을 제공합니다

## 💡 예시
![image](./img/example02.png)

위 그림과 같이, Meta-Cognitive-Framework는 다음 세 층위의 모듈을 하나의 순환 구조로 묶습니다.

- Planner 계열: Certain/Uncertain 판별, RAG Rating & Filtering, Open/Close-ended 프롬프트 라이브러리, Meta-Prompting Planner
- Verifier 계열: Perplexity 기반/Ensemble 기반 Meta Scorer, Socio-Technical 지표를 포함한 범용 Meta Scorer, Verifier 루프
- Self-Evolver 계열: Meta Score 기반 메타데이터 구축, Multi-Objective RL, Continual Learning

## ⚙️ Requirements

### Prerequisites
This project integrates multiple submodules. Make sure to clone with submodules or initialize them after cloning:

```bash
# Option 1: Clone with submodules
git clone --recursive https://github.com/HYU-AGI/Meta-Cognitive-Framework.git

# Option 2: Initialize submodules after cloning
git clone https://github.com/HYU-AGI/Meta-Cognitive-Framework.git
cd Meta-Cognitive-Framework
git submodule update --init --recursive
```

### Install Dependencies
To install requirements:
```bash
# 가상 환경 생성
conda create -n agivenv python=3.10 -y
conda activate agivenv

# 패키지 설치
pip install -r requirements.txt
```

**Submodules Included:**
- `Certain-Uncertain-Classifier`: Classifies input as certain (model knowledge) or uncertain (needs external knowledge)
- `Rating-and-Filtering-method-RAG`: Filters high-quality RAG context
- `Open-Close-ended-Prompt-Module-Library`: Prompt templates for different task types
- `Meta-Prompting-Framework-for-Automatic-Prompt-Strategy`: Automatic prompt strategy planning
- `Perplexity-based-Confidence-Scoring` & `Ensemble-Meta-Scoring`: Response quality evaluation
- `Meta-Scorer`: Comprehensive evaluation with socio-technical metrics
- `Multi-Objective-Reinforcement-Learning`: Multi-objective policy optimization
- `Continual-Learning-for-Model-Improvement`: Prevents catastrophic forgetting

**GPU Configuration:**
By default, the model uses all available GPUs. To specify GPUs:
```bash
CUDA_VISIBLE_DEVICES=0,1 ./script/run_chat_web.sh
```

## 💻 Running Meta-Cognitive-Framework

스크립트를 실행하여 파인튜닝된 모델을 테스트할 수 있습니다.

### Step 1. 스크립트 실행

```bash
./script/run_chat_web.sh
```

실행 후, `chrome`, `edge` 등의 브라우저에서 다음 주소로 접속합니다.

```text
http://127.0.0.1:7860
```

주소를 입력합니다.

### Step 2. 웹페이지에서 튜닝된 모델과 대화

![image](./img/gradio3.png)

웹 UI 상에서 프롬프트를 입력하면, Framework 내부의 Planner → Meta Scorer/Verifier → Self-Evolver 루프를 거친 결과를 확인할 수 있습니다.

## 💻 Training Meta-Cognitive-Framework

스크립트를 실행하여 Meta-Cognitive-Framework를 학습할 수 있습니다.

```bash
./script/run_train.sh
```

- 이 스크립트는 내부 설정에 따라
  - Meta-Score 기반 Self-Evolving 메타데이터를 활용하고,
  - Multi-Objective RL을 적용해 모델 정책을 업데이트하며,
  - 필요 시 Continual Learning 전략을 사용해 Catastrophic Forgetting을 줄이는 방향으로 설계되어 있습니다.

---

## 🧠 Meta-Cognitive-Framework 작동 원리

### 1. Planner: 프롬프트 전략 수립 계층

Planner 계층은 사용자의 입력 프롬프트를 분석하고, 어떤 방식으로 프롬프트를 확장·보강할지 결정합니다.

- Certain / Uncertain (Seen / Unseen) 판별  
  - `Certain-Uncertain-Classifier` 모듈을 통해, 해당 질문이 모델 내부 지식으로 해결 가능한지(Certain),  
    아니면 외부 지식이 필요한 Uncertain/Unseen 데이터인지 판별합니다.
- RAG Rating & Filtering  
  - Uncertain으로 판정된 경우, RAG 검색을 수행한 뒤  
    `Rating-and-Filtering-method-RAG` 모듈을 이용해  
    입력 프롬프트와 가장 관련성이 높고 품질이 좋은 컨텍스트만 선별합니다.
- Open/Close-ended 프롬프트 모듈 라이브러리  
  - `Open-Close-ended-Prompt-Module-Library` 에서  
    수학 문제와 같은 Close-ended Task, 요약/기획과 같은 Open-ended Task에 맞는 프롬프트 템플릿을 가져옵니다.
- Meta-Prompting Planner  
  - `Meta-Prompting-Framework-for-Automatic-Prompt-Strategy` 모듈이  
    위 정보들(Certain/Uncertain, Task 유형, RAG 컨텍스트)을 종합하여  
    “어떤 프롬프트 모듈을 조합해 최종 프롬프트를 만들지”를 자동으로 계획합니다.

결과적으로 Planner는, 단순히 하나의 프롬프트를 던지는 것이 아니라  
입력 목적과 데이터 특성에 맞는 최적의 프롬프팅 전략을 설계하는 계층입니다.

---

### 2. Verifier: 메타인지적 평가 및 재생성 루프

생성 모델이 Planner가 설계한 프롬프트로 답변을 생성하면, Verifier 계층이 다양한 기준으로 결과를 평가합니다.

- Perplexity 기반 신뢰도 측정  
  - `Perplexity-based-Confidence-Scoring` 모듈을 통해  
    Perplexity 관점에서 생성 결과의 신뢰도(confidence)를 정량적으로 측정합니다.
- Ensemble Meta Scoring  
  - `Ensemble-Meta-Scoring` 모듈은  
    Perplexity, IE, bi-directional QA, NLI, LM 기반 지표 등 여러 정량 지표를  
    분포 차이까지 고려해 하나의 Meta Score로 통합합니다.
- 정량 + 정성(Socio-Technical) 통합 Meta Scorer  
  - `Meta-Scorer` 모듈은  
    정량 지표(정확도, 신뢰도)뿐 아니라 다양성, 창의성, 안전성, 사회기술적 리스크를 함께 고려하는  
    범용 Meta Scorer를 제공합니다.
- Verifier 루프  
  - Meta Scorer의 결과가 일정 기준에 미달하면,  
    Verifier는 “다시 생각해보기”를 유도하는 Verifying 프롬프트를 구성하여 재생성을 수행합니다.
  - 이로써 모델은 스스로 자신의 출력을 검토하고, 필요할 경우 수정하는  
    메타인지적 순환 구조를 갖추게 됩니다.

---

### 3. Self-Evolver: 자기강화학습 및 Continual Learning 계층

Self-Evolver 계층은 Meta Scorer의 평가 결과를 활용해, 모델 자체를 지속적으로 개선합니다.

- Meta Score 기반 Self-Evolving 메타데이터 구축  
  - `Meta-Score-Augmented-Self-Evolving-Metadata` 모듈은  
    (프롬프트, 생성 결과, Meta Score)을 묶어  
    Self-Evolver가 학습에 활용할 수 있는 메타데이터셋을 자동으로 구축합니다.
- Multi-Objective Reinforcement Learning  
  - `Multi-Objective-Reinforcement-Learning` 모듈은  
    신뢰도, 다양성, 안전성 등 여러 Meta Score를 다목적 보상(Multi-Objective Reward)으로 사용하여  
    모델 정책을 강화학습으로 업데이트합니다.
  - DPO(Directional Preference Optimization)를 변형해  
    다양한 생성 결과를 효율적으로 학습에 활용하는 전략을 포함합니다.
- Continual Learning을 통한 장기 진화  
  - `Continual-Learning-for-Model-Improvement` 모듈은  
    새로운 데이터와 보상으로 계속 학습하면서도  
    기존 능력을 잊지 않도록 Catastrophic Forgetting을 완화하는 Continual Learning 기법을 제공합니다.
  - 이를 통해 모델은 프롬프팅/RAG에만 의존하지 않고,  
    파라미터 수준에서 장기적으로 Self-Evolving을 수행할 수 있습니다.

---

### 4. End-to-End 메타인지 순환 루프 요약

1. 사용자가 웹 UI에서 프롬프트를 입력합니다.  
2. Planner 계층이 입력을 분석하고, Certain/Uncertain 판별, RAG 컨텍스트 선별, Task 유형 분석을 거쳐  
   적합한 프롬프트 모듈을 조합해 최종 프롬프트를 구성합니다.  
3. 언어모델이 해당 프롬프트로 1차 응답을 생성합니다.  
4. Meta Scorer 계층이 1차 응답을 정량·정성 기준으로 평가하고, Verifier가 필요 시 재생성을 수행합니다.  
5. (프롬프트, 응답, Meta Score) 조합이 Self-Evolving 메타데이터로 저장됩니다.  
6. 주기적으로 Multi-Objective RL + Continual Learning을 수행해  
   모델이 다양한 목적에 대해 더 나은 성능을 내도록 스스로 진화합니다.

---

## 📚 관련 하위 저장소

이 프레임워크는 다음 하위 Github 저장소들과 함께 설계되었습니다.

- Certain/Uncertain 판별 및 Planner 계열  
  - HYU-AGI/Certain-Uncertain-Classifier  
  - HYU-AGI/Rating-and-Filtering-method-RAG  
  - HYU-AGI/Open-Close-ended-Prompt-Module-Library  
  - HYU-AGI/Meta-Prompting-Framework-for-Automatic-Prompt-Strategy

- Meta Scorer 및 Verifier 계열  
  - HYU-AGI/Perplexity-based-Confidence-Scoring  
  - HYU-AGI/Ensemble-Meta-Scoring  
  - HYU-AGI/Meta-Scorer

- Self-Evolver 계열  
  - HYU-AGI/Meta-Score-Augmented-Self-Evolving-Metadata  
  - HYU-AGI/Multi-Objective-Reinforcement-Learning  
  - HYU-AGI/Continual-Learning-for-Model-Improvement

각 하위 저장소는 이 Meta-Cognitive-Framework에서 개념적으로 사용되는 모듈을  
독립적으로 연구·개발한 결과물로, 자세한 알고리즘 및 실험 세부 내용은 각 레포를 참고하면 됩니다.
