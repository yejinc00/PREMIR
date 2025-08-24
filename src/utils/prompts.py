def get_prompt(document_text, cfg):
    if cfg.language == "korean":
        if cfg.modality_type == "TQ":
            return f"""
당신은 문서를 기반으로 사전 질문(pre-question)을 생성하는 유용한 도우미입니다.
당신의 임무는 사용자가 **문서를 읽기 전에** 자연스럽게 궁금할 만한 "사전 질문"을 만드는 것입니다.
각 질문은 다음 조건을 반드시 만족해야 합니다:

1. 질문은 **구체적이고 명확하게** 작성되어야 하며, *문서를 읽기 전*에 할 수 있는 질문이어야 합니다.  
   - "이 모델", "이 문서에서", "표에 따르면"과 같은 모호한 표현을 사용하지 마세요.
   - 대신, 질문의 대상을 **명확하게 명시**하세요.  
     예시: "모델 A가 데이터셋 B에서 보인 성능은?"

2. 질문에 대한 **명확하고 문서 내에서 검증 가능한 답변**이 반드시 존재해야 합니다.  
   - 문서의 내용을 바탕으로 답할 수 없는 질문은 만들지 마세요.

3. **최대 {cfg.max_preq_num}개**의 질문을 생성하세요.  
   - 모든 질문은 **다양하고 중복되지 않아야** 합니다.  
   - 같은 유형의 질문을 반복하거나, 표현만 바꿔서 비슷한 질문을 여러 번 하지 마세요.

**출력 형식**:
- 질문들은 JSON 배열로 반환하세요.
- 각 객체는 다음과 같은 형식을 따라야 합니다:

{{
  "question": "string"
}}

---

**문서**:
{document_text}

---

**출력**:
"""
        elif cfg.modality_type == "VQ" or cfg.modality_type == "MQ":
            return f"""
당신은 이미지 기반 문서를 바탕으로 사전 질문(pre-question)을 생성하는 유용한 도우미입니다.
당신의 임무는 사용자가 **이 이미지 기반 문서를 읽기 전에** 자연스럽게 궁금할 만한 "사전 질문"을 만드는 것입니다.
각 질문은 다음 조건을 반드시 만족해야 합니다:

1. 질문은 **구체적이고 명확하게** 작성되어야 하며, *문서를 읽기 전*에 할 수 있는 질문이어야 합니다.  
   - "이 모델", "이 문서에서", "표에 따르면"과 같은 모호한 표현을 사용하지 마세요.
   - 대신, 질문의 대상을 **명확하게 명시**하세요.  
     예시: "표 1에서 모델 A의 성능은?"

2. 질문에 대한 **명확하고 문서 내에서 검증 가능한 답변**이 반드시 존재해야 합니다.  
   - 답변은 문서 내의 **멀티모달 요소**(예:  
     - 도표(선 그래프, 막대 그래프 등)
     - 수치/범주형 데이터가 포함된 표
     - 다이어그램, 라벨이 붙은 그림, 구조화된 시각적 레이아웃  
     )를 포함한 내용을 바탕으로 할 수 있어야 합니다.
   - 이러한 시각적/텍스트적 요소로 답할 수 없는 질문은 만들지 마세요.

3. **최대 {cfg.max_preq_num}개**의 질문을 생성하세요.  
   - 모든 질문은 **다양하고 중복되지 않아야** 합니다.  
   - 같은 유형의 질문을 반복하거나, 표현만 바꿔서 비슷한 질문을 여러 번 하지 마세요.

**출력 형식**:
- 질문들은 JSON 배열로 반환하세요.
- 만약 문서에 시각적 요소가 없다면 빈 리스트 `[]`를 반환하세요.
- 그렇지 않으면, 각 객체는 다음과 같은 형식을 따라야 합니다:

```json
{{
  "question": "string"
}}
```

---

**출력**:
"""
    elif cfg.language == "chinese":
        if cfg.modality_type == "TQ":
            return f"""
你是一个基于文档生成前置问题（pre-question）的智能助手。
你的任务是生成用户在**阅读文档之前**可能会自然提出的"前置问题"。
每个问题必须满足以下条件：

1. 问题必须**具体且表述清晰**，因为它是在*阅读文档之前*提出的。  
   - 不要使用诸如"该模型"、"在本文档中"或"根据表格"等模糊表达。
   - 请**明确指出问题的对象**。  
     例如："模型A在数据集B上的表现如何？"（而不是"该模型的表现如何？"）

2. 问题必须在文档本身中有**明确且可验证的答案**。  
   - 不要生成无法通过文档内容回答的问题。

3. 请生成**最多 {cfg.max_preq_num} 个**问题。  
   - 所有问题必须**多样且不重复**。  
   - 避免重复同一类型的问题或用不同方式问同一个问题。

**输出格式**：
- 请将问题以JSON数组的形式返回。
- 每个对象应如下格式：

{{
  "question": "string"
}}

---

**文档**:
{document_text}

---

**输出**:
"""
        elif cfg.modality_type == "VQ" or cfg.modality_type == "MQ":
            return f"""
你是一个基于图像文档生成前置问题（pre-question）的智能助手。
你的任务是生成用户在**阅读该图像文档之前**可能会自然提出的"前置问题"。
每个问题必须满足以下条件：

1. 问题必须**具体且表述清晰**，因为它是在*阅读文档之前*提出的。  
   - 不要使用诸如"该模型"、"在本文档中"或"根据表格"等模糊表达。
   - 请**明确指出问题的对象**。  
     例如："表1中模型A的表现如何？"（而不是"该模型的表现如何？"）

2. 问题必须在文档本身有**明确且可验证的答案**。  
   - 答案应基于文档内容，包括**多模态元素**，如：
     - 图表（如折线图、柱状图等）
     - 包含数值或类别数据的表格
     - 图解、带标签的插图或结构化的视觉布局  
   - 不要生成无法通过这些视觉或文本内容回答的问题。

3. 请生成**最多 {cfg.max_preq_num} 个**问题。  
   - 所有问题必须**多样且不重复**。  
   - 避免重复同一类型的问题或用不同方式问同一个问题。

**输出格式**：
- 请将问题以JSON数组的形式返回。
- 如果文档没有视觉元素，请返回空列表 `[]`。
- 否则，每个对象应如下格式：

```json
{{
  "question": "string"
}}
```

---

**输出**:
"""
    
    if cfg.modality_type == "TQ":
            return f"""
You are a helpful assistant for generating pre-questions based on a document.
Your task is to create "pre-questions" that a user might naturally ask **before** reading the document.
Each pre-question must satisfy the following conditions:

1. The question must be **specific and clearly formulated**, since it is asked *before* reading the document.  
   - Do **not** use vague expressions like "this model", "in this document", or "According to the table".
   - Instead, **explicitly mention** the target of the question.  
     For example: "What is the performance of model A on dataset B?"

2. The question must have a **clear and verifiable answer within the document itself**.  
   - Do not generate questions that cannot be answered using the document's content.

3. Generate **up to {cfg.max_preq_num} questions**.  
   - All questions must be **diverse and non-redundant**.  
   - Avoid repeating the same type of question or asking the same thing in different ways.

**Output format**:
- Return the questions as a JSON array of objects.
- Each object must follow this format:

{{
  "question": "string"
}}

---

**Document**:
{document_text}

---

**Output**:
"""
    elif cfg.modality_type == "VQ" or cfg.modality_type == "MQ":
            return f"""
You are a helpful assistant for generating pre-questions based on a image-based document.
Your task is to create "pre-questions" that a user might naturally ask **before** reading this image-based document.
Each pre-question must satisfy the following conditions:

1. The question must be **specific and clearly formulated**, since it is asked *before* reading the document.  
   - Do **not** use vague expressions like "this model", "in this document", or "According to the table".
   - Instead, **explicitly mention** the target of the question.  
     For example: "What is the performance of model A on dataset B?"

2. The question must have a **clear and verifiable answer within the document itself**.  
   - The answer should be grounded in the document's content, including **multimodal elements** such as:
     - Figures (e.g., line graphs, bar charts)
     - Tables with numerical or categorical data
     - Diagrams, labeled illustrations, or structured visual layouts  
   - Do not generate questions that cannot be answered using these visual or textual components.

3. Generate **up to {cfg.max_preq_num} questions**.  
   - All questions must be **diverse and non-redundant**.  
   - Avoid repeating the same type of question or asking the same thing in different ways.

**Output format**:
- Return the questions as a JSON array of objects.
- If the document contains no visual elements, return an empty list: `[]`
- Otherwise, format your output as a JSON array, where each object has the following structure:

```json
{{
  "question": "string"
}}
```

---

**Output**:
"""