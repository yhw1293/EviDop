"""Generate a formulation analysis with the EviDop Qwen3-32B adapter."""

from .formulation import validate

BASE_MODEL = "Qwen/Qwen3-32B"
ADAPTER = "yhwang903/EviDop-Qwen3-32B-LoRA"

SYSTEM_MESSAGE = (
    "You analyze nominal Mn-rich lithium manganese iron phosphate cathode formulations. "
    "Distinguish the supplied evidence from possible mechanisms. "
    "Treat site occupancy, local structure, and electrochemical performance "
    "as questions to check rather than established properties."
)


def messages(formulation):
    checked = validate(formulation)
    composition = ", ".join(
        f"{element}={value}" for element, value in checked["m_site"].items()
    )
    objective = formulation.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("NLMA generation requires a nonempty objective")
    context = formulation.get("source_context", "")
    if not isinstance(context, str):
        raise ValueError("source_context must be a string")
    request = (
        f"Host: LMFP/C. Nominal M-site coefficients: {composition}.\n"
        f"Experimental objective: {objective.strip()}\n"
    )
    if context.strip():
        request += f"Supplied context: {context.strip()}\n"
    request += (
        "Write a concise report covering expected benefits, plausible mechanisms, "
        "risks and limitations, and matched comparison experiments. "
        "Use only supplied sources for explicit literature claims and identify "
        "the measurements that would distinguish competing explanations."
    )
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": request},
    ]


def generate(formulation, adapter=ADAPTER, revision=None, max_new_tokens=768):
    conversation = messages(formulation)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ValueError("Install inference dependencies with pip install -e '.[inference]'") from exc
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map="auto", torch_dtype="auto"
    )
    model = PeftModel.from_pretrained(model, adapter, revision=revision)
    model.eval()
    rendered = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    input_device = model.get_input_embeddings().weight.device
    if input_device.type != "meta":
        encoded = encoded.to(input_device)
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=max_new_tokens, do_sample=False
        )
    report = tokenizer.decode(output[0, encoded.input_ids.shape[-1] :], skip_special_tokens=True)
    return {
        "sample_id": formulation.get("sample_id"),
        "base_model": BASE_MODEL,
        "adapter": adapter,
        "adapter_revision": revision,
        "report": report.strip(),
    }
