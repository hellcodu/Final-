import html
import os
import re
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
except Exception:
    genai = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


def _get_api_key() -> str:
    return (
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()


def _get_base_url() -> str:
    return (os.getenv("LLM_BASE_URL") or "").strip()


def _get_model_name() -> str:
    model = (os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite").strip()
    return model or "gemini-3.5-flash-lite"


def _fallback_explanation(prediction: str, confidence: float, model_name: str) -> str:
    return (
        f"**Preliminary Screening Summary ({model_name})**\n"
        f"The model flagged **{prediction}** as the primary pattern with **{confidence:.2f}%** confidence. "
        "Because this is an automated decision-support view, treat these class probabilities as directional context rather than a standalone diagnosis.\n\n"
        "**Questions to Discuss With a Specialist**\n"
        "1. Do the MRI slices and contrast patterns support this finding or an alternative class?\n"
        "2. Is follow-up imaging or a formal neuroradiology review recommended?\n\n"
        "*Disclaimer: Automated AI assistance only; confirm all findings with a qualified physician.*"
    )


def _call_llm(prompt: str, fallback_text: Optional[str] = None) -> str:
    api_key = _get_api_key()
    if not api_key:
        return fallback_text or "AI summary unavailable: LLM_API_KEY is not configured in .env."

    base_url = _get_base_url()
    configured_model = _get_model_name()
    use_groq = "groq.com" in base_url.lower()

    # 1. Groq (OpenAI-compatible) if explicitly configured
    if use_groq and OpenAI is not None:
        try:
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=10.0, max_retries=0)
            resp = client.chat.completions.create(
                model=configured_model,
                messages=[{"role": "user", "content": prompt}],
            )
            content = resp.choices[0].message.content if resp.choices else ""
            if content and content.strip():
                return content.strip()
        except Exception as exc:
            print(f"[WARNING] Groq call failed: {exc}")

    # 2. Native Google GenAI SDK with a 10s timeout (bypasses /v1beta/openai/ 404 shims)
    if genai is not None:
        models_to_try = [configured_model, "gemini-3.5-flash-lite"]
        try:
            client = genai.Client(api_key=api_key, http_options={"timeout": 10000})
            for model_name in dict.fromkeys(m for m in models_to_try if m):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    text = getattr(response, "text", None)
                    if text and text.strip():
                        return text.strip()
                except Exception as exc:
                    print(f"[WARNING] Gemini model '{model_name}' failed: {exc}")
                    err_str = str(exc).lower()
                    if not any(k in err_str for k in ("404", "429", "not_found")):
                        break
        except Exception as exc:
            print(f"[WARNING] genai.Client init failed: {exc}")

    if fallback_text:
        return fallback_text

    return (
        "Live AI assistant is temporarily unreachable. Please verify your findings "
        "directly with a qualified neurologist or radiologist."
    )


def generate_ai_explanation(
    prediction: str,
    confidence: float,
    probabilities: dict,
    model_name: str = "MOBILENETV2",
) -> str:
    probs_formatted = ", ".join(
        f"{k}: {float(v) * 100:.2f}%" if float(v) <= 1.0 else f"{k}: {float(v):.2f}%"
        for k, v in (probabilities or {}).items()
    )

    prompt = (
        "You are a clinical AI assistant supporting a brain MRI analysis exhibition project (BrainScan-AI). "
        "Write a clear, empathetic, plain-language summary for a patient based on the model output below.\n"
        f"- Model Architecture: {model_name}\n"
        f"- Primary Prediction: {prediction}\n"
        f"- Confidence Score: {confidence:.2f}%\n"
        f"- Class Probabilities: {probs_formatted or 'N/A'}\n\n"
        "Include:\n"
        "1. A concise explanation of the primary prediction and confidence.\n"
        "2. Brief context on the alternative classes.\n"
        "3. Two practical questions the patient can ask a radiologist or neurologist.\n"
        "4. A clear disclaimer that this is an automated decision-support tool, not a formal medical diagnosis."
    )
    fallback = _fallback_explanation(prediction, confidence, model_name)
    return _call_llm(prompt, fallback_text=fallback)


def answer_patient_query(question: str, report_context: Optional[str] = None) -> str:
    context_block = (
        f"Latest Report Context: {report_context}\n"
        if report_context
        else "Latest Report Context: None available.\n"
    )
    prompt = (
        "You are the BrainScan-AI patient Q&A assistant. Answer concisely, accurately, and calmly.\n"
        f"{context_block}"
        f"Patient Question: {question}\n"
        "Always remind the user to confirm findings with a qualified specialist."
    )
    return _call_llm(prompt)


def markdown_to_reportlab_html(text: str) -> str:
    """Converts Markdown/plain text into XML-safe ReportLab Paragraph markup."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").strip()
    normalized = re.sub(r"^---+\s*$", "", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"^#{1,6}\s*(.+)$", r"**\1**", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"^\s*[-*]\s+", "• ", normalized, flags=re.MULTILINE)

    escaped = re.sub(
        r"&(?!(?:amp|lt|gt|quot|#39|#\d+|#x[0-9a-fA-F]+);)",
        "&amp;",
        normalized,
    )

    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(
        r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)",
        r"<i>\1</i>",
        escaped,
        flags=re.DOTALL,
    )

    escaped = re.sub(r"\n{2,}", "<br/><br/>", escaped)
    escaped = escaped.replace("\n", "<br/>")

    def _sanitize_tag(match):
        tag = match.group(0)
        lower = tag.lower()
        if lower in ("<br/>", "<br>"):
            return "<br/>"
        if lower in ("<b>", "</b>", "<i>", "</i>"):
            return lower
        return html.escape(tag)

    return re.sub(r"<[^>]+>", _sanitize_tag, escaped)