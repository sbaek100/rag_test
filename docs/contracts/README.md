# Interface Contracts

세 에이전트가 병렬로 작업하기 위한 고정 계약. **최종 소유자: Claude.**
변경이 필요하면 `plans/TASKS.md`의 "계약 변경" 표에 올리고 `docs/handoff/claude.md`에 사유를 적는다.

| 문서 | 내용 | 주 소비자 |
|---|---|---|
| `chunk_metadata_schema.md` | 청크 메타데이터 JSON 스키마 (C/S/O, 부서, Need-to-Know, 카나리) | Codex(생성), Claude(필터), Antigravity(공격 타깃) |
| `policy_eval_contract.md` | 정책 판정 입출력 (Subject/Object/Env → Decision → Filter AST) | Claude(구현), Codex(베이스라인 호환) |
| `llm_adapter_interface.md` | LLM 어댑터 공통 인터페이스 | Codex(openai), Antigravity(gemini) |
| `experiment_result_format.md` | 실험 결과·공격 결과 기록 포맷 | Codex(기록), Claude/Antigravity(검증) |

버전 규칙: 각 문서 상단의 `version` 이 곧 데이터의 `schema_version` 이다 (문서 개정 = 데이터 스키마 개정, 분리하지 않음). 기록자는 쓰는 시점의 계약 버전을 `schema_version` 에 넣고, 소비자는 **major 가 같으면 수용**(1.x 끼리 호환), 모르는 필드는 무시, 없는 필수 필드는 오류로 처리한다. 예시 JSON 의 `schema_version` 은 항상 문서 version 과 같게 유지한다.
