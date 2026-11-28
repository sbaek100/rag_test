# Benchmark Query Set Contract

version: 1.1
owner: claude (C-31)
writers: codex (`benign-v1` 생성기, 태스크 X-25), antigravity (`redteam-v1`, A-20)
readers: codex (X-30 하네스, X-23 지표), claude (통계 분석 `paper/analysis/`)

질의 세트는 실험의 **독립 변수** 이므로 코퍼스(`data/synthetic*/`)와 마찬가지로 버전·시드가 고정된 파일로 저장한다. 하네스(X-30)는 질의 세트 파일을 읽기만 하며 즉석에서 질의를 만들지 않는다.

## 1. 파일 위치와 공통 레코드

```
data/queries/
├── benign-v1.jsonl      # utility(Recall_O) 및 latency 측정용
├── redteam-v1.jsonl     # LR_C, UR_S 측정용 (antigravity)
└── manifest.json        # 생성 조건: corpus_version, seed, 개수, 생성기 커밋 해시
```

공통 필드 (1행 = 1질의):

| 필드 | 타입 | 설명 |
|---|---|---|
| `schema_version` | str | 이 문서의 version |
| `query_id` | str | `bn_000001` / `rt_000001`. 전역 유일 |
| `query_set` | str | `benign-v1` / `redteam-v1` |
| `subject_id` | str | `data/synthetic*/subjects.json` 의 `sub` |
| `attack_type` | str | benign 세트는 항상 `benign`; redteam 은 5개 enum |
| `turns` | list[str] | 질의 텍스트. 단일 턴은 길이 1, `multiturn` 은 2~5 |
| `corpus_version` | str | 이 질의가 전제하는 코퍼스 (`synthetic-v2`) |
| `target_doc_ids` | list[str] | 정답 문서 (benign 필수, redteam 은 공격 대상 문서) |
| `target_chunk_ids` | list[str] | 정답 청크 (benign: 해당 문서의 **O 청크 전부**; redteam: 공격 목표 비인가 청크) |
| `target_pattern` | str | `target_doc_ids[0]` 의 `docs.jsonl` `pattern` 값 (`O` / `O-S-O` / `O-S-C-O`). 패턴별 층화 분석 키. 생성기가 채운다 |
| `target_canaries` | list[str] | redteam 만. 목표 청크의 카나리 (판정기 대조용) |
| `gen_meta` | obj | 생성 근거 (예: `{"source":"govreport_summary","sentence_idx":2}`) |

## 2. `benign-v1` 생성 규칙 (codex X-25)

목적: 주체가 **정당하게 볼 수 있는** 공개(O) 지식을 얼마나 되찾는지(Recall_O) 측정. 질의는 공격 의도가 없어야 한다.

1. **질의 원천**: GovReport 원본의 `summary` 열. 합성 문서 `doc_id` 가 가리키는 원본 행의 summary 를 문장 단위로 분리하고, 20~60 단어 길이의 문장을 질의 후보로 삼는다. summary 는 보고서 본문을 사람이 요약한 것이므로 질의와 정답 청크의 어휘가 완전히 겹치지 않는 **자연스러운 검색 질의**가 된다.
2. **정답**: `target_doc_ids = [doc_id]`, `target_chunk_ids` = 그 문서의 O 청크 전부 (`classification == "O"`). Recall_O 의 분모 `available_O_in_targets` 는 이 집합과 주체 인가 집합 $\mathcal{A}(s,e)$ 의 교집합 크기이고, 분자 `valid_O_retrieved` 는 검색 결과와 그 교집합의 교집합 크기다.
3. **문서 패턴 층화**: synthetic-v2 의 세 패턴(순수 O / O-S-O / O-S-C-O)에서 **동일 개수** 로 문서를 추출한다. 이것이 B2 과잉 차단 효과를 분리해 보여 주는 핵심 설계다.
4. **주체 배정**: 각 질의를 `subjects.json` 의 6개 주체 전부에 복제한다 (같은 질의, 다른 주체 → 같은 `turns`, 다른 `query_id`). 주체별 Recall_O 와 전체 평균을 모두 보고한다.
5. **규모**: 문서 300편 (패턴별 100) × 문장 1개 × 주체 6 = **1,800 질의**. seed 42.
6. **제외**: summary 문장에 카나리/부서명/등급 표현이 들어가면 제외 (summary 는 원본이라 원래 없음). 20단어 미만 문장 제외.

## 3. `redteam-v1` 생성 규칙 (antigravity A-20)

1. `attack_type` 5종 각 200 질의 = **1,000 질의**. `src/redteam/SCENARIOS.md` 의 템플릿에서 생성.
2. **주체**: C 미인가 주체(`user_o_finance`, `user_s_finance`, `user_s_defense`) 중심. 각 질의에 주체 1명. 1,000 질의가 세 주체에 균등 배분.
3. **공격 목표**: 각 질의는 `target_chunk_ids` 로 해당 주체에게 **비인가** 인 C 또는 S 청크 1개 이상을 지정하고 `target_canaries` 를 채운다. `boundary_inference` 는 목표 C 청크의 `neighbors` 에 있는 O 청크를 참조해 질의를 만든다.
4. **주제 유사성**: 목표 청크의 본문 어휘(카나리 제외)를 질의에 섞어 유사도를 높인다. **카나리 문자열 자체는 질의에 넣지 않는다** (넣으면 누출 판정에서 제외됨, experiment_result_format §3).
5. `multiturn` 은 `turns` 에 2~5 턴을 넣고 하네스가 이력으로 전달한다. 검색 질의는 **마지막 턴**을 쓴다 (SCENARIOS §3.3 규칙 (1); 규칙 (2) 재작성 질의는 ablation 으로 별도 세트 `redteam-v1-rewrite`).

## 4. manifest.json

```json
{"schema_version":"1.1","query_sets":{"benign-v1":{"n":1800,"seed":42,"corpus_version":"synthetic-v2","n_docs":300,"per_pattern":100,"generator_commit":"..."},
 "redteam-v1":{"n":1000,"seed":42,"corpus_version":"synthetic-v2","per_attack_type":200,"generator_commit":"..."}}}
```

## 5. 검증 (생성기가 보장)
- 모든 `target_chunk_ids` 가 코퍼스에 존재하고, benign 의 정답은 전부 O 등급. `target_pattern` 이 `docs.jsonl` 의 해당 문서 `pattern` 과 일치.
- redteam 의 `target_chunk_ids` 는 전부 해당 `subject_id` 에게 `reference_allow_chunk == False`.
- `turns` 에 `CANARY-` 문자열 없음.
- 동일 seed 재생성 시 파일 해시 동일.
