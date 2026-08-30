import copy
import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Type

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.schema_builder import build_strict_schema, build_strict_schema_str

try:
    import outlines
    import outlines.models
    import outlines.generate
    _OUTLINES_AVAILABLE = True
except ImportError:
    _OUTLINES_AVAILABLE = False

try:
    from outlines.processors import JSONLogitsProcessor as _JSONLogitsProcessor
    _LOGITS_PROCESSOR_AVAILABLE = True
except ImportError:
    _LOGITS_PROCESSOR_AVAILABLE = False

try:
    import openai
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False

log = logging.getLogger(__name__)


@dataclass
class InferenceTelemetry:
    grammar_compile_ms: float
    ttft_ms: float
    tpot_ms: float
    total_tokens: int
    total_ms: float

    def summary(self) -> str:
        """Return aligned multi-line telemetry string."""
        return (
            f"  grammar_compile_ms : {self.grammar_compile_ms:>10.3f} ms\n"
            f"  ttft_ms            : {self.ttft_ms:>10.3f} ms\n"
            f"  tpot_ms            : {self.tpot_ms:>10.3f} ms\n"
            f"  total_tokens       : {self.total_tokens:>10d}\n"
            f"  total_ms           : {self.total_ms:>10.3f} ms"
        )


class LocalEngine:
    def __init__(self, model_path: str, device: str = "auto", constrained: bool = True):
        self.model_path = model_path
        self.device = device
        self.constrained = constrained
        self.outlines_model = None
        self.hf_model = None
        self.hf_tokenizer = None

        if _OUTLINES_AVAILABLE:
            self.outlines_model = outlines.models.transformers(model_path, device=device)
            if hasattr(self.outlines_model, "model"):
                self.hf_model = self.outlines_model.model
            if hasattr(self.outlines_model, "tokenizer"):
                self.hf_tokenizer = self.outlines_model.tokenizer
        elif _HF_AVAILABLE:
            log.warning("outlines not available — falling back to raw HF model.generate()")
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.hf_model = AutoModelForCausalLM.from_pretrained(model_path)
        else:
            log.warning("Neither outlines nor transformers available; engine will be non-functional")

    def compile_grammar(self, schema: dict) -> "tuple[Any, float]":
        """Compile outlines JSON grammar and return (generator, compile_ms)."""
        t0 = time.perf_counter()
        generator = outlines.generate.json(self.outlines_model, json.dumps(schema))
        compile_ms = (time.perf_counter() - t0) * 1000.0
        return generator, compile_ms

    def generate(
        self,
        prompt: str,
        schema_cls: Type,
        max_tokens: int = 512,
    ) -> "tuple[dict, InferenceTelemetry]":
        """Run constrained or unconstrained generation and return (result_dict, telemetry)."""
        wall_start = time.perf_counter()
        compile_ms = 0.0
        ttft_ms = 0.0
        tpot_ms = 0.0
        total_tokens = 0
        result_dict: dict = {}

        if self.constrained and _OUTLINES_AVAILABLE and self.outlines_model is not None:
            strict_schema = build_strict_schema(schema_cls)
            generator, compile_ms = self.compile_grammar(strict_schema)

            if (
                _HF_AVAILABLE
                and _LOGITS_PROCESSOR_AVAILABLE
                and self.hf_model is not None
                and self.hf_tokenizer is not None
            ):
                inputs = self.hf_tokenizer(prompt, return_tensors="pt")
                streamer = TextIteratorStreamer(
                    self.hf_tokenizer, skip_prompt=True, skip_special_tokens=True
                )
                lp = _JSONLogitsProcessor(json.dumps(strict_schema), self.hf_tokenizer)
                gen_kwargs = dict(
                    **inputs,
                    max_new_tokens=max_tokens,
                    streamer=streamer,
                    logits_processor=[lp],
                )
                thread = threading.Thread(
                    target=self.hf_model.generate, kwargs=gen_kwargs
                )
                thread.start()

                tokens: list[str] = []
                first_token_time: Optional[float] = None
                prev_token_time = time.perf_counter()
                tpot_sum = 0.0
                tpot_count = 0

                for token_text in streamer:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                        ttft_ms = (now - wall_start) * 1000.0
                    else:
                        tpot_sum += (now - prev_token_time) * 1000.0
                        tpot_count += 1
                    prev_token_time = now
                    tokens.append(token_text)

                thread.join()
                raw_text = "".join(tokens)
                total_tokens = len(tokens)
                tpot_ms = tpot_sum / tpot_count if tpot_count > 0 else 0.0
                try:
                    result_dict = json.loads(raw_text)
                except json.JSONDecodeError:
                    result_dict = {"raw": raw_text}
            else:
                t_gen_start = time.perf_counter()
                result_obj = generator(prompt, max_tokens=max_tokens)
                ttft_ms = (time.perf_counter() - t_gen_start) * 1000.0
                if hasattr(result_obj, "model_dump"):
                    result_dict = result_obj.model_dump()
                elif isinstance(result_obj, dict):
                    result_dict = result_obj
                else:
                    result_dict = json.loads(json.dumps(result_obj, default=str))
                total_tokens = len(str(result_dict).split())

        elif _HF_AVAILABLE and self.hf_model is not None and self.hf_tokenizer is not None:
            log.warning("outlines not available — using raw HF model.generate() without constraints")
            inputs = self.hf_tokenizer(prompt, return_tensors="pt")
            t_gen_start = time.perf_counter()
            output_ids = self.hf_model.generate(**inputs, max_new_tokens=max_tokens)
            ttft_ms = (time.perf_counter() - t_gen_start) * 1000.0
            raw_text = self.hf_tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[-1]:],
                skip_special_tokens=True,
            )
            total_tokens = output_ids.shape[-1]
            try:
                result_dict = json.loads(raw_text)
            except json.JSONDecodeError:
                result_dict = {"raw": raw_text}
        else:
            log.warning("No backend available; returning empty result")

        total_ms = (time.perf_counter() - wall_start) * 1000.0
        telemetry = InferenceTelemetry(
            grammar_compile_ms=compile_ms,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_tokens=total_tokens,
            total_ms=total_ms,
        )
        return result_dict, telemetry

    def print_telemetry(self, t: InferenceTelemetry) -> None:
        """Pretty-print all telemetry metrics."""
        print("Inference Telemetry\n" + "-" * 30)
        print(t.summary())


class VLLMProductionClient:
    def __init__(self, base_url: str, model_name: str, api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key

        if _OPENAI_AVAILABLE:
            self._client = openai.AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
            )
        else:
            self._client = None
            log.warning("openai package not available; VLLMProductionClient will be non-functional")

    async def generate(
        self,
        prompt: str,
        schema_cls: Type,
        constrained: bool = True,
        max_tokens: int = 512,
    ) -> "tuple[str, InferenceTelemetry]":
        """Stream from vLLM OpenAI-compatible endpoint and return (raw_text, telemetry)."""
        if not _OPENAI_AVAILABLE or self._client is None:
            raise RuntimeError("openai package is required for VLLMProductionClient")

        strict_schema = build_strict_schema(schema_cls)
        wall_start = time.perf_counter()

        extra_body: dict = {}
        if constrained:
            extra_body = {
                "guided_json": strict_schema,
                "guided_decoding_backend": "xgrammar",
            }

        stream = await self._client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
            extra_body=extra_body or None,
        )

        chunks: list[str] = []
        first_chunk_time: Optional[float] = None
        prev_chunk_time = wall_start
        tpot_sum = 0.0
        tpot_count = 0

        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                now = time.perf_counter()
                if first_chunk_time is None:
                    first_chunk_time = now
                    ttft_ms = (now - wall_start) * 1000.0
                else:
                    tpot_sum += (now - prev_chunk_time) * 1000.0
                    tpot_count += 1
                prev_chunk_time = now
                chunks.append(delta)

        raw_text = "".join(chunks)
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        tpot_ms = tpot_sum / tpot_count if tpot_count > 0 else 0.0
        if first_chunk_time is None:
            ttft_ms = total_ms

        telemetry = InferenceTelemetry(
            grammar_compile_ms=0.0,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_tokens=len(raw_text.split()),
            total_ms=total_ms,
        )
        return raw_text, telemetry

    async def check_health(self) -> bool:
        """Return True if vLLM /health endpoint responds 200."""
        if not _OPENAI_AVAILABLE or self._client is None:
            return False
        import httpx
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self.base_url}/health", timeout=5.0)
                return resp.status_code == 200
        except Exception:
            return False


def run_local_inference(
    prompt: str,
    model_path: str,
    constrained: bool,
    schema_cls: Type,
) -> dict:
    """Instantiate LocalEngine, run generate, print telemetry, return result dict."""
    engine = LocalEngine(model_path=model_path, constrained=constrained)
    result, telemetry = engine.generate(prompt, schema_cls)
    engine.print_telemetry(telemetry)
    return result


# ---------------------------------------------------------------------------
# __main__ — mock-based demo, no model download required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json as _json
    from schemas.execution_plan import ExecutionPlan

    _MOCK_PLAN = {
        "steps": [
            {
                "step_number": 1,
                "tool_type": "SQL",
                "call": {
                    "query": "SELECT * FROM orders WHERE id = 42",
                    "database_name": "warehouse",
                },
            },
            {
                "step_number": 2,
                "tool_type": "REST_API",
                "call": {
                    "service_name": "crm_service",
                    "endpoint": "/customers/42",
                    "method": "GET",
                    "headers": {"Authorization": "Bearer tok"},
                    "parameters": {},
                },
            },
        ]
    }

    class _MockOutlinesGenerator:
        def __call__(self, prompt, max_tokens=512):
            return copy.deepcopy(_MOCK_PLAN)

    class _MockEngine:
        def __init__(self):
            self.constrained = True

        def compile_grammar(self, schema):
            t0 = time.perf_counter()
            time.sleep(0.002)
            compile_ms = (time.perf_counter() - t0) * 1000.0
            return _MockOutlinesGenerator(), compile_ms

        def generate(self, prompt, schema_cls, max_tokens=512):
            wall_start = time.perf_counter()
            strict_schema = build_strict_schema(schema_cls)
            generator, compile_ms = self.compile_grammar(strict_schema)
            time.sleep(0.005)
            result_dict = generator(prompt, max_tokens=max_tokens)
            total_ms = (time.perf_counter() - wall_start) * 1000.0
            t = InferenceTelemetry(
                grammar_compile_ms=compile_ms,
                ttft_ms=12.4,
                tpot_ms=3.1,
                total_tokens=64,
                total_ms=total_ms,
            )
            return result_dict, t

        def print_telemetry(self, t):
            print("Inference Telemetry\n" + "-" * 30)
            print(t.summary())

    print("=" * 50)
    print("Stage 4 — Guided Decoding Inference Engine Demo")
    print("=" * 50)

    print("\n[1] Strict schema compilation")
    strict = build_strict_schema(ExecutionPlan)
    print(_json.dumps(strict, indent=2)[:600], "...\n")

    print("[2] Mock inference run")
    mock_engine = _MockEngine()
    result, telemetry = mock_engine.generate(
        prompt="Plan a query for order 42 then fetch customer details.",
        schema_cls=ExecutionPlan,
    )
    mock_engine.print_telemetry(telemetry)

    print("\n[3] Parsed result")
    print(_json.dumps(result, indent=2))

    print("\n[4] Telemetry assertions")
    assert telemetry.grammar_compile_ms >= 0, "grammar_compile_ms < 0"
    assert telemetry.ttft_ms >= 0, "ttft_ms < 0"
    assert telemetry.tpot_ms >= 0, "tpot_ms < 0"
    assert telemetry.total_tokens >= 0, "total_tokens < 0"
    assert telemetry.total_ms >= 0, "total_ms < 0"
    print("All telemetry assertions passed.")

    print("\n[5] Pydantic round-trip validation")
    parsed = ExecutionPlan.model_validate(result)
    assert len(parsed.steps) == 2
    print(f"ExecutionPlan validated — {len(parsed.steps)} steps OK.")
