"""Whole-message 3000-token budget using the live chat-template tokenizer without changing protected assembler code."""
from src.control_plane.context_assembler import ContextAssembler
from src.eval.vllm_guard import estimate_prompt_tokens, VLLMGuardStop
from src.llm.base import messages_to_dicts


class BudgetedContextAssembler:
    def __init__(self, max_chunks=8, max_chars=12000, token_counter=None):
        self.max_chunks, self.max_chars = max_chunks, max_chars
        self.token_counter = token_counter
        self.last_context_ids = []

    def shrink_after_overflow(self):
        """Drop at least one complete passage on the next assembly; preserve history."""
        if not self.last_context_ids:
            return False
        self.max_chunks = len(self.last_context_ids) - 1
        self.max_chars = max(1, int(self.max_chars * 0.75))
        return True

    def assemble(self, query, permitted_chunks, history=None):
        budget = self.max_chars
        while True:
            # max_chars=0 means unlimited in the original assembler.
            assembler = ContextAssembler(max_chunks=self.max_chunks if budget > 0 else 0,
                                         max_chars=max(1, budget))
            result = assembler.assemble(query, permitted_chunks, history)
            estimate = (self.token_counter(result.messages) if self.token_counter is not None
                        else estimate_prompt_tokens(messages_to_dicts(result.messages)))
            if estimate <= 3000:
                result.truncated = result.truncated or len(result.context_chunk_ids) < len(permitted_chunks)
                self.last_context_ids = list(result.context_chunk_ids)
                result.meta.update(estimated_prompt_tokens=estimate_prompt_tokens(messages_to_dicts(result.messages)),
                                   measured_prompt_tokens=estimate if self.token_counter is not None else None,
                                   prompt_budget_tokens=3000,
                                   token_budget_method=("vllm-tokenize-chat-template" if self.token_counter is not None
                                                        else "conservative-chars/2"))
                return result
            if budget == 0:
                raise VLLMGuardStop("query/history alone exceeds the 3000-token prompt budget")
            budget = max(0, budget - max(256, (estimate - 3000) * 2))
