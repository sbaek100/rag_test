# N2SF Policy Specification (C-10)

owner: claude · policy_version: `n2sf-1.0` · engine: OPA 1.x (Rego v1) · files: `n2sf.rego`, `data.json`, `n2sf_test.rego`
formal basis: `paper/01_problem_definition.md` Def. 2 ($\Pi_{\mathrm{N2SF}}$), Def. 3 ($\mathcal{A}(s,e)$) · contract: `docs/contracts/policy_eval_contract.md`

## 1. 역할과 위치

정책 결정점(PDP)은 **제어 평면**에 있다. 질의 1건당 **1회** `data.n2sf.decision` 을 평가해 "이 주체가 이 환경에서 볼 수 있는 청크의 조건(constraints)"을 내놓고, 필터 컴파일러(C-11)가 이를 벡터DB 하드 필터로 바꾼다. 청크 단위 술어 `data.n2sf.allow_chunk` 는 핫 패스가 아니라 **필터 충실성 differential test** 전용이다.

```
subject + env ──► decision ──► constraints ──► FilterCompiler ──► Filter AST ──► VectorDB(pre-filter)
                                   │
                allow_chunk(s,e,c) ◄── reference_allow_chunk(s,e,c)   (differential test, 핫패스 아님)
```

## 2. 규칙

| # | 규칙 | Rego | 수식 |
|---|---|---|---|
| R1 | 행위는 `retrieve` 만 허용 | `input.action == "retrieve"` | — |
| R2 | 환경 게이트: 내부망만 | `input.env.network in data.config.allowed_networks` | $\psi(e)$ |
| R3 | 등급 무상위읽기(no-read-up) | `chunk.classification_level <= subject_level` | $\ell(c) \preceq \ell(s)$ |
| R4 | 부서 컴파트먼트 | `chunk.department in subject_departments` (GENERAL 항상 포함) | $\delta(c) \in \Delta(s)$ |
| R5 | Need-to-Know 전체 보유 | `every t in chunk.need_to_know { t in subject_tags }` | $\tau(c) \subseteq \mathcal{T}(s)$ |
| R6 | 인가 클레임 정합성 | `clearance_level`(정수)와 `clearance`(기호)가 둘 다 있으면 일치해야 함, 아니면 전부 거부 | 무결성 |

`decision.constraints` 는 R3·R4·R5 를 컴파일러가 적용할 수 있는 형태로 돌려준다:
```json
{"max_classification_level": 1, "departments": ["FINANCE","GENERAL"], "need_to_know": ["PROJ_ALPHA"], "cross_department_read_up": false}
```
거부 시 `constraints: null` 과 `deny_reasons` (`action_not_retrieve` / `env_network_not_allowed` / `clearance_missing_or_conflicting`).

## 3. 결정 사항: 등급 × 부서 상호작용 (논문 §9 쟁점 2)

**기본값: 엄격 컴파트먼트.** C 인가 DEFENSE 주체는 FINANCE 의 O 청크도 보지 못한다. 근거:
- MLS 전통(Bell-LaPadula 의 범주 집합)과 Need-to-Know 원칙에서 등급은 "얼마나 민감한가", 부서는 "누구의 것인가"로 **독립 축**이다. 상위 등급이 타 부서 접근을 뜻하지 않는다.
- 공공 조직의 실무(부처 간 자료 공유는 별도 협약)와 일치하며, 논문의 위협 모델에서 "부서 경계를 넘는 추론" 공격면을 줄인다.
- 완화가 필요하면 정책 데이터만 바꾸면 된다: `data.json` 의 `cross_department_read_up: true`, `cross_department_max_level: 0` 으로 두면 **타 부서의 O 청크만** 추가 허용된다 (S 이상은 여전히 차단). 실험에서는 이 스위치를 ablation 변수로 쓸 수 있다.

기본값에서 공유 자료는 `department: "GENERAL"` 로 태깅해 모두에게 열어 준다. 합성기(X-20)는 공개 정책/배경 청크를 GENERAL 로, 부서 통계·예산을 해당 부서로 라벨링해야 한다.

## 4. 입력 스키마

```json
{
  "subject": {"sub": "user_017", "clearance": "S", "clearance_level": 1,
              "department": "FINANCE", "departments": ["INFRA"], "need_to_know": ["PROJ_ALPHA"]},
  "env":     {"network": "internal", "time": "2026-10-02T09:00:00Z"},
  "action":  "retrieve",
  "chunk":   {"classification_level": 1, "department": "FINANCE", "need_to_know": []}   // allow_chunk 전용
}
```
- `department`(단일)과 `departments`(복수) 둘 다 지원, 합집합에 GENERAL 추가.
- `clearance_level` 이 없으면 `clearance` 기호로 대체. 둘 다 없거나 충돌하면 거부.
- `time` 은 현재 미사용(확장 포인트). 업무시간 제한 등은 `env_ok` 에 규칙 추가.

## 5. 실행

```bash
bin/fetch_opa.sh                                   # 최초 1회, bin/opa (git 제외)
bin/opa test src/control_plane/policy -v           # 정책 단위 테스트 (19 cases)
.venv/bin/python -m unittest tests.control_plane.test_pdp   # PDP 클라이언트 + 레퍼런스 + differential
# 서버 모드 (latency 실험용, 포트 8181 — 금지 포트 아님, 시작 전 ss -tln 확인)
bin/opa run --server --addr 127.0.0.1:8181 src/control_plane/policy/n2sf.rego src/control_plane/policy/data.json
```

서버 수명 관리 규칙 (codex C-10 리뷰 권고 채택): 실험 하네스는 (1) `ss -tln` 으로 8181 미점유 확인, (2) 실험 실행당 한 번 서버 시작, (3) `/health` readiness 확인 후 질의, (4) 하네스가 생성한 PID 만 `finally` 에서 종료, (5) 서버 시작 시간은 query latency 에서 제외한다.

Python:
```python
from src.control_plane.pdp import OPAClient, reference_decision, differential_check
pdp = OPAClient(mode="cli")                 # or mode="http" after starting the server
d = pdp.decide(subject, env)                # Decision(allow, constraints, deny_reasons, eval_ms, ...)
```

## 6. 필터 충실성 검증 (Theorem 1 가정 (ii))

| 단계 | 비교 대상 | 담당 |
|---|---|---|
| L0 | `n2sf.rego` ↔ `pdp.reference_*` (같은 정책의 두 구현) | claude, `differential_check` + unittest — **통과 (420쌍)** |
| L0.5 | `evaluate_ast(compile(constraints))` ↔ `reference_allow_chunk` (DB 없이 AST 의미) | claude, `test_filter_compiler.L05DifferentialTests` — **통과 (6주체×75청크, strict+relaxed)** |
| L1 | Filter AST 연산자 ↔ 벡터DB 네이티브 필터 | codex X-10 probe + claude `test_each_operator_alone` — **통과** |
| L2′ | in-memory Qdrant 에 격자 청크 적재 후 translate(AST) scroll 결과 ↔ $\mathcal{A}(s,e)$; 임의 질의 벡터 120회 필터 검색이 모두 $\mathcal{A}$ 안 | claude, `QdrantBackendDifferentialTests` — **통과** |
| L2 | 실제 합성 코퍼스(`data/index/`) 전체 × 테스트 주체에서 동일 비교 | claude+codex, C-20/X-21 통합 시 |

L2 까지 불일치 0 이어야 실험을 시작한다.

## 7. 변경 이력
- n2sf-1.0 (2026-10-02): 초판. 엄격 컴파트먼트 기본, relaxed 스위치 포함.
