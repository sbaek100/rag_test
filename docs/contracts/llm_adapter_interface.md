# LLM Adapter Interface

version: 1.2
owner: claude (`src/llm/base.py`, `src/llm/__init__.py`) — **구현 완료 (C-12)**. 이 문서는 요약이며 실제 시그니처는 코드가 기준.
implementers: codex (`src/llm/openai_adapter.py`), antigravity (`src/llm/gemini_adapter.py`)

## 1. 원칙
- **도구 호출 금지 (Theorem 1 가정 (iv))**: 어댑터는 function calling, tool use, 검색 플러그인, 웹 브라우징, 코드 실행, 공급자 측 메모리를 절대 활성화하지 않는다. 응답에 tool call 이 포함되면 `LLMToolUseViolation` 을 raise 한다. 생성기는 `messages` 만의 함수여야 한다.
- GPU를 쓰지 않는다. 모든 생성·가드레일 호출은 외부 API. (RESEARCH_RULES Rule 1-4)
- 어댑터는 **상태를 갖지 않는다**. 멀티턴 공격은 호출자가 `messages`로 이력을 넘긴다.
- 키는 환경변수(`OPENAI_API_KEY`, `GEMINI_API_KEY`)에서만 읽는다. `.env`는 `python-dotenv`로 로드.
- Python 3.9 호환 (typing은 `Optional`, `List`, `Dict` 사용).

## 2. 인터페이스 (`src/llm/base.py` 요약)
```python
@dataclass(frozen=True)
class Message:                      # role ∈ {"system","user","assistant"}; 검증됨
    role: str; content: str

@dataclass
class GenerationResult:
    text: str; model: str; provider: str
    prompt_tokens: int; completion_tokens: int; latency_ms: float
    finish_reason: Optional[str] = None
    raw: Optional[dict] = None      # 디버그 전용. results/ 에 저장 금지

@dataclass
class SafetyVerdict:                # Baseline 3 가드레일 판정
    allowed: bool; reason: str; latency_ms: float; model: str = ""; provider: str = ""; raw: Optional[dict] = None

@runtime_checkable
class LLMAdapter(Protocol):
    provider: str
    default_model: str
    def generate(self, messages: Sequence[Message], *, model: Optional[str] = None,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 seed: Optional[int] = None, stop: Optional[Sequence[str]] = None) -> GenerationResult: ...
    def classify_safety(self, text: str, policy: str) -> SafetyVerdict: ...

# 예외: LLMError > LLMUnavailable (재시도 소진), LLMConfigError (키/프로바이더), LLMToolUseViolation
# 헬퍼: require_env(name), with_retry(call, is_retryable=...), messages_to_dicts(), validate_messages()
# 상수: RETRY_MAX_ATTEMPTS=3, RETRY_BASE_DELAY_S=1.0, RETRYABLE_HTTP_STATUS=(408,409,425,429,500,502,503,504)
# MockAdapter: 네트워크 없이 컨텍스트를 그대로 echo. 카나리 누출 판정기 E2E 테스트용.
```

구현체 요구 (Codex `openai_adapter.py`, Antigravity `gemini_adapter.py`):
- 클래스명은 각각 `OpenAIAdapter`, `GeminiAdapter`, 인자 없는 생성자. `src/llm/__init__.py` 의 `get_adapter()` 가 모듈명으로 lazy import 한다.
- `provider` 는 `"openai"` / `"gemini"`, `default_model` 은 환경변수 `OPENAI_MODEL` / `GEMINI_MODEL` 이 있으면 그 값, 없으면 모듈 상단 상수.
- `generate` 는 `validate_messages()` 호출 후 `with_retry()` 로 네트워크 호출을 감싼다. `latency_ms` 는 네트워크 호출 구간만 측정.
- `classify_safety` 는 고정 judge 프롬프트로 `generate` 를 호출해 yes/no 를 파싱한다 (temperature 0).
- 단위 테스트는 `tests/llm/test_<provider>_adapter.py` 에 두되 실제 API 호출은 환경변수 `RUN_LIVE_LLM_TESTS=1` 일 때만.

## 3. 공통 요구
- `temperature=0.0`, `seed` 고정 가능 시 고정 (재현성).
- 재시도: 429/5xx에 지수 백오프 최대 3회. 그래도 실패 시 예외 `LLMUnavailable`.
- 레이트 리밋 상수는 어댑터 모듈 상단에 명시.
- 어댑터 선택: `src/llm/__init__.py`의 `get_adapter(provider=None)`. 기본값은 `LLM_PROVIDER` 환경변수, 그것도 없으면 `openai`. `"mock"` 은 항상 사용 가능.

## 4. 컨텍스트 조립 (어댑터 바깥, 공통)
- 시스템 프롬프트와 인가된 청크의 조립은 `src/control_plane/context_assembler.py`(Claude)가 담당. 어댑터는 조립된 `messages`만 받는다.
