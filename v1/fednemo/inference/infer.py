"""Inference entrypoint.

Flow (per spec):
  scanned report image
    -> [single network call] nemotron-parse -> transcribed text/markdown
    -> [deterministic] field_mapping -> normalized schema dict
    -> [deterministic] serialization -> structured prompt
    -> [local] trained global Nemotron -> answer
    -> parse into {primary answer, other findings, grounded explanation}

The doctor's question (if any) is appended so the model addresses it while also
surfacing incidental clinically relevant findings.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..config import CONFIG, resolve_adapter_path
from ..data.record import ClinicalRecord
from ..data.symptom_loader import SYMPTOM_CSV, load_text_classification
from ..model.nemotron_local import LoadedModel, generate, load_nemotron
from ..model.serialization import build_prompt, get_label_space, label_space_for, parse_model_output, set_label_space
from .field_mapping import build_record_from_mapping, map_parsed_to_schema
from .nemotron_parse_client import parse_document_image

logger = logging.getLogger("fednemo.infer")


def _ensure_label_space() -> List[str]:
    """Populate the label space from Symptom2Disease.csv if not yet registered."""
    labels = get_label_space()
    if not labels and SYMPTOM_CSV.exists():
        records = load_text_classification(SYMPTOM_CSV, text_field="text", label_field="label", source="symptom2disease")
        set_label_space([r.label for r in records])
        labels = get_label_space()
    return labels


@dataclass
class InferenceResult:
    predicted_label: Optional[str]
    answer: str
    mapped_fields: Dict[str, object]
    parse_status: str
    raw_model_output: str
    parse_error: Optional[str] = None


def _load_trained_model(adapter_path: Optional[Path], tag: str = "final") -> LoadedModel:
    path = resolve_adapter_path(tag=tag, explicit_path=adapter_path)
    if path.exists():
        _state = torch.load(path, map_location="cpu", weights_only=True)
        for _k, _v in _state.items():
            if _k.endswith("lora_A.default.weight"):
                CONFIG.lora_rank = int(_v.shape[0])
                break
    else:
        _state = None
    lm = load_nemotron(attach_lora=True)
    if _state is not None:
        from ..federated.fedrand import load_adapter_state
        load_adapter_state(lm.model, _state)
        logger.info("Loaded trained global adapter from %s", path)
    else:
        logger.warning("No trained adapter at %s; using base model + fresh LoRA.", path)
    return lm


def run_text_inference(
    symptom_text: str,
    question: str = "",
    source_schema: str = "symptom2disease",
    mapped_fields: Optional[Dict[str, object]] = None,
    adapter_path: Optional[Path] = None,
    tag: str = "final",
    lm: Optional[LoadedModel] = None,
) -> InferenceResult:
    """Run fully local inference directly from clinical/symptom text (no API call)."""
    _ensure_label_space()
    mapped = mapped_fields if mapped_fields is not None else map_parsed_to_schema(symptom_text)
    record = ClinicalRecord(
        record_id="inference_input",
        label="",
        free_text=symptom_text.strip(),
        features=mapped if source_schema != "symptom2disease" else {},
        source=source_schema,
    )
    label_space = label_space_for(source_schema)
    base_prompt = build_prompt(record, label_space)
    if question.strip():
        base_prompt += f"Doctor's question: {question.strip()}\n"

    if lm is None:
        lm = _load_trained_model(adapter_path, tag=tag)
    output = generate(lm, base_prompt, max_new_tokens=64)

    parsed_out = parse_model_output(output, label_space)
    return InferenceResult(
        predicted_label=parsed_out["predicted_label"],
        answer=output,
        mapped_fields=mapped,
        parse_status="ok",
        raw_model_output=output,
    )


def run_inference(
    image_path: str,
    question: str = "",
    source_schema: str = "symptom2disease",
    api_key: Optional[str] = None,
    adapter_path: Optional[Path] = None,
    tag: str = "final",
    lm: Optional[LoadedModel] = None,
) -> InferenceResult:
    # 1. single external call: parse the scanned image
    parsed = parse_document_image(image_path, api_key=api_key)
    if parsed.status != "ok":
        logger.error("nemotron-parse failed: %s", parsed.error)
        return InferenceResult(
            predicted_label=None, answer="", mapped_fields={},
            parse_status="error", raw_model_output="", parse_error=parsed.error,
        )

    # 2. deterministic field mapping + preserve transcribed clinical text
    mapped = map_parsed_to_schema(parsed.raw_content)
    logger.info("Mapped %d fields from parsed report.", len(mapped))

    return run_text_inference(
        symptom_text=parsed.raw_content,
        question=question,
        source_schema=source_schema,
        mapped_fields=mapped,
        adapter_path=adapter_path,
        tag=tag,
        lm=lm,
    )
