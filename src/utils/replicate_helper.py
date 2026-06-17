"""
Helper functions for calling LLM APIs.

Dispatch:
  - openai/<model>     -> direct OpenAI API (preferred when OPENAI_API_KEY is set
                         or /tmp/.openai_key_session is present)
  - anthropic/<model>  -> direct Anthropic API for frontier (4.x) models when
                         ANTHROPIC_API_KEY is set; older Replicate-hosted models
                         stay on Replicate to preserve historical results.
  - google/gemini-*    -> direct Gemini API when GEMINI_API_KEY (or GOOGLE_API_KEY)
                         is set; falls back to Replicate otherwise. Note: the
                         Gemini-3-Pro main study was run via Replicate, so do NOT
                         use the direct path for that study's reproduction.
  - everything else    -> Replicate API
"""
import os
import time
from dotenv import load_dotenv

load_dotenv()

# Optional: pick up session-local API keys written by the cross-model batch
# driver. Never echoed and never written to .env.
for _env_var, _path in (("OPENAI_API_KEY", "/tmp/.openai_key_session"),
                        ("ANTHROPIC_API_KEY", "/tmp/.anthropic_key_session"),
                        ("GEMINI_API_KEY", "/tmp/.gemini_key_session")):
    if _env_var not in os.environ and os.path.exists(_path):
        try:
            with open(_path) as _f:
                os.environ[_env_var] = _f.read().strip()
        except Exception:
            pass

# The google-genai SDK accepts either GEMINI_API_KEY or GOOGLE_API_KEY.
# Normalize so a user who set GOOGLE_API_KEY doesn't need to set both.
if "GEMINI_API_KEY" not in os.environ and os.environ.get("GOOGLE_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]


class APIError(Exception):
    """Custom exception for API failures after all retries"""
    pass


def _call_openai_direct(model_name: str, prompt: str, max_tokens: int,
                        reasoning_effort: str, max_retries: int) -> str:
    """Call OpenAI's API directly (used when OPENAI_API_KEY is set)."""
    from openai import OpenAI
    client = OpenAI()  # picks up OPENAI_API_KEY from env

    # Strip the "openai/" prefix used in settings files
    model_id = model_name.split("/", 1)[-1] if model_name.startswith("openai/") else model_name

    is_reasoning_model = model_id.startswith(("o1", "o3", "o4")) or "gpt-5" in model_id

    print(f"\n[OpenAI direct API call to {model_id}]")

    last_err = None
    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
            )
            if is_reasoning_model:
                # max_completion_tokens for reasoning models counts BOTH internal
                # reasoning tokens AND visible output. At reasoning_effort=high,
                # GPT-5.1 routinely uses 8k+ tokens on reasoning alone; the
                # historical default of 1024 was being exhausted by reasoning,
                # producing empty output that the simulator silently coerced to
                # contribute=0. Set a generous floor based on reasoning_effort.
                reasoning_floor = {
                    "high":   32000,   # DV/RP at high reasoning routinely exceeded 16K
                    "medium":  8000,
                    "low":     2048,
                    "none":    1024,
                }.get(reasoning_effort or "medium", 8000)
                kwargs["max_completion_tokens"] = max(max_tokens, reasoning_floor)
                if reasoning_effort and reasoning_effort != "none":
                    kwargs["reasoning_effort"] = reasoning_effort
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = 0.7
            r = client.chat.completions.create(**kwargs)
            text = (r.choices[0].message.content or "").strip()
            print(f"Response: \n{text}")
            return text
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"⚠️ OpenAI API error (attempt {attempt + 1}/{max_retries}): {last_err}")
                print(f"   Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"❌ OpenAI API error (final attempt): {last_err}")
                raise APIError(f"OpenAI API failed after {max_retries} attempts: {last_err}")
    raise APIError(f"OpenAI API failed after {max_retries} attempts: {last_err}")


def _call_anthropic_direct(model_name: str, prompt: str, max_tokens: int, max_retries: int) -> str:
    """Call Anthropic's API directly (used when ANTHROPIC_API_KEY is set)."""
    import anthropic
    client = anthropic.Anthropic()  # picks up ANTHROPIC_API_KEY from env

    # Strip the "anthropic/" prefix used in settings files
    model_id = model_name.split("/", 1)[-1] if model_name.startswith("anthropic/") else model_name

    print(f"\n[Anthropic direct API call to {model_id}]")

    last_err = None
    for attempt in range(max_retries):
        try:
            r = client.messages.create(
                model=model_id,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(blk.text for blk in r.content if hasattr(blk, "text")).strip()
            print(f"Response: \n{text}")
            return text
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"⚠️ Anthropic API error (attempt {attempt + 1}/{max_retries}): {last_err}")
                print(f"   Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"❌ Anthropic API error (final attempt): {last_err}")
                raise APIError(f"Anthropic API failed after {max_retries} attempts: {last_err}")
    raise APIError(f"Anthropic API failed after {max_retries} attempts: {last_err}")


# Map the project's string-valued thinking_level (used by the Replicate-hosted
# Gemini-3-Pro path) onto the integer thinking_budget that the direct Gemini API
# expects. Values follow the google-genai SDK convention:
#   -1  -> dynamic (model decides)
#    0  -> disabled
#   >0  -> upper bound on thinking tokens
# These are intentionally generous defaults; tune per-model if needed.
_GEMINI_THINKING_BUDGET = {
    "none": 0,
    "low": 512,
    "medium": 4096,
    "high": -1,
}


def _call_gemini_direct(model_name: str, prompt: str, max_tokens: int,
                        thinking_level: str, max_retries: int) -> str:
    """Call Google's Gemini API directly via the google-genai SDK.

    Used when GEMINI_API_KEY (or GOOGLE_API_KEY) is set. The Replicate-hosted
    Gemini-3-Pro path is preserved for reproducing the main study's results;
    new cross-model and smoke-test runs should use this direct path.
    """
    from google import genai
    from google.genai import types

    # Client picks up GEMINI_API_KEY from env automatically.
    client = genai.Client()

    # Strip the "google/" prefix used in settings files.
    model_id = (
        model_name.split("/", 1)[-1] if model_name.startswith("google/") else model_name
    )

    print(f"\n[Gemini direct API call to {model_id}]")

    config_kwargs = dict(
        max_output_tokens=max_tokens,
        temperature=0.7,
    )
    if thinking_level:
        budget = _GEMINI_THINKING_BUDGET.get(thinking_level.lower())
        if budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=budget
            )
            print(f"[DEBUG] thinking_budget set to: {budget} (level={thinking_level})")
        else:
            print(f"⚠️ Unknown thinking_level '{thinking_level}'; using model default.")

    last_err = None
    for attempt in range(max_retries):
        try:
            r = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            text = (r.text or "").strip()
            print(f"Response: \n{text}")
            return text
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"⚠️ Gemini API error (attempt {attempt + 1}/{max_retries}): {last_err}")
                print(f"   Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"❌ Gemini API error (final attempt): {last_err}")
                raise APIError(f"Gemini API failed after {max_retries} attempts: {last_err}")
    raise APIError(f"Gemini API failed after {max_retries} attempts: {last_err}")


def call_replicate(model_name: str, prompt: str, max_tokens: int = 1024, reasoning_effort: str = None, thinking_level: str = None, max_retries: int = 3) -> str:
    """
    Call a model via Replicate API with retry logic

    Args:
        model_name: Model identifier (e.g., 'claude-3.5-sonnet', 'llama-3-70b', 'gpt-4o-mini')
        prompt: The prompt to send
        max_tokens: Maximum response length
        reasoning_effort: Reasoning effort level for OpenAI reasoning models (e.g., 'none', 'low', 'medium', 'high' for GPT-5.1)
        thinking_level: Thinking level for Gemini models (e.g., 'low', 'high' for Gemini-3-Pro)
        max_retries: Maximum number of retry attempts (default: 3)

    Returns:
        Model's response as string

    Raises:
        APIError: If all retries fail
    """
    # Dispatch: route OpenAI / frontier-Anthropic / Gemini models to direct APIs when keys are set.
    if model_name.startswith("openai/") and os.environ.get("OPENAI_API_KEY"):
        return _call_openai_direct(model_name, prompt, max_tokens, reasoning_effort, max_retries)
    # Anthropic frontier models (claude-{haiku,sonnet,opus}-4-x or 4-y) are not on Replicate;
    # route them to Anthropic direct when a key is available.
    if model_name.startswith("anthropic/") and os.environ.get("ANTHROPIC_API_KEY"):
        # Older Replicate-hosted models (claude-3.5-haiku) should still go through Replicate
        # to preserve already-computed results.
        if any(tag in model_name for tag in ("4-5", "4-6", "4.5", "4.6", "opus-4")):
            return _call_anthropic_direct(model_name, prompt, max_tokens, max_retries)
    # Gemini models: route to direct API when a key is set. The main-study Gemini-3-Pro
    # runs were done via Replicate; keep that path intact by simply not setting
    # GEMINI_API_KEY when reproducing those results.
    if model_name.startswith("google/") and os.environ.get("GEMINI_API_KEY"):
        return _call_gemini_direct(model_name, prompt, max_tokens, thinking_level, max_retries)

    import replicate

    print(f"\n[API Call to {model_name}]")
    print(f"Prompt preview: \n{prompt}")

    # Use the exact model name from settings
    model_id = model_name

    # Build input parameters
    input_params = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7
    }

    # Add model-specific reasoning/thinking parameters
    if "gpt-5.1" in model_name or "openai/gpt-5.1" in model_id:
        input_params["reasoning_effort"] = reasoning_effort if reasoning_effort else "none"
        print(f"[DEBUG] reasoning_effort parameter set to: {input_params['reasoning_effort']}")
    elif "gemini" in model_name.lower() or "google/gemini" in model_id:
        if thinking_level:
            input_params["thinking_level"] = thinking_level
            print(f"[DEBUG] thinking_level parameter set to: {input_params['thinking_level']}")

    # Retry loop with exponential backoff
    for attempt in range(max_retries):
        try:
            # Run the model
            output = replicate.run(
                model_id,
                input=input_params
            )

            # Collect response (output is a generator)
            response = "".join(output)

            print(f"Response: \n{response}")
            return response.strip()

        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"

            if attempt < max_retries - 1:
                # Not the last attempt, retry with exponential backoff
                wait_time = 2 ** attempt  # 1s, 2s, 4s
                print(f"⚠️ API Error (attempt {attempt + 1}/{max_retries}): {error_msg}")
                print(f"   Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                # Last attempt failed, raise exception
                print(f"❌ API Error (attempt {attempt + 1}/{max_retries}): {error_msg}")
                print(f"   All {max_retries} retry attempts failed!")
                raise APIError(f"API call failed after {max_retries} attempts: {error_msg}")

    # Should never reach here, but just in case
    raise APIError(f"API call failed after {max_retries} attempts")

