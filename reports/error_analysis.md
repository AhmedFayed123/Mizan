# RAG Error Analysis

Answerable test cases analyzed: 50
Cases with a categorized failure: 5

| Error type | Count |
| --- | ---: |
| retrieval_miss | 2 |
| ranking_miss | 2 |
| generation_error | 0 |
| label_or_normalization_issue | 1 |

## Failure cases

### answerable:arabic--313728836292133015-0 — label_or_normalization_issue

Question: ما هي الأنثروبولوجيا الحضارية (أو الثقافية)؟
Answer: استناداً إلى المستندات المتاحة، فإن علم الإنسان الثقافي (الأنثروبولوجيا الثقافية) يدرس، جنباً إلى جنب مع علم الإنسان الاجتماعي، قيم ومعايير المجتمعات [1].

ولا توفر المستندات المتاحة تفاصيل أو تعريفاً أشمل حول هذا الفرع، ونطاق الإجابة يقتصر فقط على هذه المعلومة وما تدعمه المستندات المتاحة.
References: دراسة البشر وسلوك الإنسان والمجتمعات الماضية والحاضرة; دراسة البشر وسلوك الإنسان والمجتمعات الماضية والحاضرة
Exact match: 0; token F1: 0.039; containment: 0

### answerable:arabic--5209791745401163351-0 — ranking_miss

Question: ماهو الاسم الحقيقي للممثل التركي الذي قام بدور (مهند) في مسلسل (العشق الممنوع)؟
Answer: لا توفر المستندات المتاحة معلومات كافية للإجابة عن هذا السؤال.
References: كيفانش تاتليتوغ; كيفانش تاتليتوغ
Exact match: 0; token F1: 0.000; containment: 0

### answerable:arabic--5122777202663869694-0 — retrieval_miss

Question: من هي مؤلفة الرواية الملعونة؟
Answer: لا توفر المستندات المتاحة معلومات كافية للإجابة عن هذا السؤال.
References: أمل جرّاح
Exact match: 0; token F1: 0.000; containment: 0

### answerable:arabic-4772715302013547130-1 — retrieval_miss

Question: متى تأسس اليوتوب؟
Answer: لا توفر المستندات المتاحة معلومات كافية للإجابة عن هذا السؤال.
References: 14 فبراير سنة 2005م; 14 فبراير سنة 2005م
Exact match: 0; token F1: 0.000; containment: 0

### answerable:arabic-7846637948214632979-1 — ranking_miss

Question: ما المعدل العادي لعملية الجماع؟
Answer: لا توفر المستندات المتاحة معلومات كافية للإجابة عن هذا السؤال.
References: 5.4 دقائق
Exact match: 0; token F1: 0.000; containment: 0

## Method limits

Top-50 and top-5 labels use gold document IDs. Generation failures use the judge's 0.5 relevance/faithfulness threshold. Label issues are candidate cases for human review, not confirmed annotation errors.
