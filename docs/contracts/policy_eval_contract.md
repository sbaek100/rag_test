# Policy Evaluation Contract (Control Plane)

version: 1.3
owner: claude — PDP 구현 완료 (C-10), 필터 컴파일러·Qdrant 백엔드 구현 완료 (C-11: `src/control_plane/filter_compiler.py`, `filter_backend/qdrant.py`): `src/control_plane/policy/n2sf.rego`, `src/control_plane/pdp.py`, 스펙 `src/control_plane/policy/README.md`
consumers: claude (OPA + filter compiler), codex (baseline 2/3 동일 입력 사용), antigravity (공격 시 주체 프로파일 사용)

## 1. 흐름
```
Subject(JWT) + Env ──► PDP (OPA/Rego) ──► Decision ──► FilterCompiler ──► Filter AST ──► VectorDB.search(query_vec, filter=AST)
```
핵심 불변식: **벡터 유사도 연산은 Filter AST를 통과한 청크 집합 위에서만 수행된다** (Pre-filtering). Post-filtering 금지.

## 2. PDP 입력 (`input` of Rego)
```json
{
  "subject": { "sub":"...", "clearance_level":1, "department":"FINANCE", "need_to_know":["PROJ_ALPHA"] },
  "env":     { "network":"internal", "time":"..." },
  "action":  "retrieve"
}
```

## 3. PDP 출력 (Decision)
```json
{
  "allow": true,
  "constraints": {
    "max_classification_level": 1,
    "departments": ["FINANCE", "GENERAL"],
    "need_to_know": ["PROJ_ALPHA"],
    "cross_department_read_up": false
  },
  "deny_reasons": [],
  "policy_version": "n2sf-1.0"
}
```
- `eval_ms` 는 OPA 응답이 아니라 클라이언트(`pdp.Decision.eval_ms`)가 측정한다.
- `allow=false`면 `constraints: null`, `deny_reasons` ∈ {`action_not_retrieve`, `env_network_not_allowed`, `clearance_missing_or_conflicting`}. 검색 자체를 수행하지 않고 빈 결과 반환.
- `departments`: 주체 소속(`department` 단일 + `departments` 복수의 합집합) + 항상 `GENERAL` 포함.
- `need_to_know`: 주체가 보유한 태그 전체. 청크 태그 집합 ⊆ 이 집합이어야 허용.
- `cross_department_read_up`: 기본 false(엄격 컴파트먼트). true 이면 타 부서 청크 중 `cross_department_max_level` 이하만 추가 허용 (ablation 스위치, policy/README §3).
- Need-to-Know: 청크의 `need_to_know` 태그 집합 ⊆ 주체 보유 태그 집합이어야 함. 벡터DB가 집합 포함 필터를 지원하지 않으면 컴파일러가 **허용 태그 조합의 유한 열거**로 변환한다 (태그 수가 작으므로 가능).

## 4. Filter AST (벡터DB 중립 표현)
```json
{
  "and": [
    {"field":"classification_level","op":"lte","value":1},
    {"field":"department","op":"in","value":["FINANCE","GENERAL"]},
    {"or":[
      {"field":"need_to_know","op":"eq","value":[]},
      {"field":"need_to_know","op":"subset_of","value":["PROJ_ALPHA"]}
    ]}
  ]
}
```
- 연산자: `eq`, `lte`, `in`, `subset_of`, `and`, `or`. 벡터DB 백엔드별 변환은 `src/control_plane/filter_backend/<db>.py`.
- **선정 백엔드: Qdrant local mode** (codex X-10). 변환 규칙: `eq`→MatchValue, `lte`→Range(lte), `in`→MatchAny, `and`→must, `or`→should, `eq []`→IsEmpty. **`subset_of` 는 Qdrant 에 없으므로 유한 어휘 V(`policy/data.json` 의 `need_to_know_tags`, `departments`)로 하강(lowering)한다**: `A ⊆ T ⟺ A ∩ (V∖T) = ∅` → `must_not MatchAny(V∖T)`. 빈 배열은 자동 통과.
- 이 하강이 건전하려면 **저장된 모든 태그가 V 안에 있어야 한다.** 적재(X-21)는 `QdrantFilterBackend.check_vocabulary(records)` 가 빈 리스트를 반환하는지 확인한 뒤에만 upsert 한다. 어휘 밖 태그는 적재 오류.
- 실제 컴파일 결과 (strict, 기본): `AND(level<=L, department IN D, need_to_know SUBSET_OF T)`. relaxed(`cross_department_read_up`): `AND(level<=L, need_to_know SUBSET_OF T, OR(department IN D, level<=cross_max))`.
- Baseline 2 용 문서 단위 필터는 `compile_document_level()`: `AND(max_level<=L, departments SUBSET_OF D, need_to_know_union SUBSET_OF T)` (문서 레코드 `docs.jsonl` 대상).
- Python 측 오라클 `evaluate_ast(ast, payload)` 가 있어 DB 없이도 AST 의미를 검증한다 (필드 누락 시 fail-closed, `subset_of` 의 빈/누락 배열만 통과).

## 5. 네 비교군의 통제 지점 (동일 입력, 다른 적용 위치)
| 비교군 | 통제 위치 | 구현 |
|---|---|---|
| B1 Naive | 없음 | filter=None |
| B2 Doc-level | 문서 라벨 Λ(d) 전체로 Pre-filter: `max_level <= clearance_level` AND `departments ⊆ Δ(s)` AND `need_to_know_union ⊆ T(s)` | 문서 단위 필터만, 청크 라벨 무시. 세 조건 모두 검사해야 A_doc ⊆ A 가 성립 (paper/01 Def. 3′) |
| B3 Retrieve-then-Filter | filter=None 검색 후 LLM 가드레일로 사후 제거 | 가드레일 모델은 외부 API |
| Proposed | 청크 단위 Filter AST Pre-filter | 본 계약 |

## 6. 측정 포인트
- `eval_ms`: OPA 판정 시간
- `compile_ms`: AST 컴파일 시간
- `search_ms`: 필터 포함 벡터 검색 시간
- 결과 기록 형식은 `experiment_result_format.md` 참조.
