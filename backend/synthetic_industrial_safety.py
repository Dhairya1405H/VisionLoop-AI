from __future__ import annotations

import hashlib
import json
import os
import random
import re
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from backend.supabase_storage import (
    is_supabase_enabled,
    sb_download_synthetic_image,
    sb_list_synthetic_scenes,
    sb_read_synthetic_scene,
    sb_save_synthetic_scene,
    sb_save_synthetic_scene_metadata,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


GENERATOR_VERSION = 3
IMAGE_WIDTH = 960
IMAGE_HEIGHT = 680
POSITION_ORDER = ("left", "center", "right")
HAZARD_LABELS = {
    "oil_spill": "oil spill",
    "exposed_cable": "exposed electrical cable",
    "blocked_aisle": "blocked aisle",
}

Position = Literal["left", "center", "right"]
FireExtinguisherPosition = Literal["left", "right"]
HazardType = Literal["oil_spill", "exposed_cable", "blocked_aisle"]
QuestionCategory = Literal[
    "workers",
    "personal_protective_equipment",
    "fire_safety",
    "hazards",
    "vehicles",
    "pedestrians",
    "traffic_signals",
    "road_signs",
    "lane_markings",
    "road_hazards",
]
SyntheticReviewStatus = Literal["pending", "approved", "rejected"]


class ImageFamilyDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family_id: str
    image_family_name: str
    application_scenario: str
    scene_type: str
    safety_context: str


IMAGE_FAMILY_REGISTRY = {
    "industrial_safety": ImageFamilyDefinition(
        family_id="industrial_safety",
        image_family_name="Industrial Safety & Equipment Inspection",
        application_scenario="Workplace safety audits and equipment inspection.",
        scene_type="factory_floor",
        safety_context=(
            "Inspect worker PPE, fire-safety equipment, and visible factory-floor hazards."
        ),
    ),
    "road_traffic_safety": ImageFamilyDefinition(
        family_id="road_traffic_safety",
        image_family_name="Road Traffic & Driving Safety",
        application_scenario="Autonomous driving perception checks and road safety audits.",
        scene_type="urban_intersection",
        safety_context=(
            "Inspect vehicles, pedestrians, traffic signals, road signs, lane markings, and road hazards."
        ),
    ),
}


class InvalidSyntheticIdentifier(ValueError):
    pass


class SyntheticQuestionNotFound(KeyError):
    pass


class ApprovedReferenceEditError(ValueError):
    pass


class WorkerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: Position
    wears_helmet: bool
    wears_safety_vest: bool
    visible: bool = True


class FireExtinguisherSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: FireExtinguisherPosition
    visible: bool = True


class SafetyHazardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hazard_type: HazardType
    position: Position
    visible: bool = True


class SyntheticSceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workers: list[WorkerSpec] = Field(default_factory=list, max_length=3)
    fire_extinguishers: list[FireExtinguisherSpec] = Field(
        default_factory=list,
        max_length=2,
    )
    hazards: list[SafetyHazardSpec] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def positions_must_be_unique(self) -> "SyntheticSceneSpec":
        position_groups = (
            [worker.position for worker in self.workers],
            [item.position for item in self.fire_extinguishers],
            [hazard.position for hazard in self.hazards],
        )
        if any(len(positions) != len(set(positions)) for positions in position_groups):
            raise ValueError("Objects of the same type must use unique positions.")
        return self


class SyntheticGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=5, ge=1, le=50)
    seed: int = Field(default=2026, ge=0, le=2_147_483_647)
    scene_specs: list[SyntheticSceneSpec] | None = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def explicit_scenes_must_match_count(self) -> "SyntheticGenerationRequest":
        if self.scene_specs is not None and len(self.scene_specs) != self.count:
            raise ValueError("scene_specs must contain exactly count scene definitions.")
        return self


class SyntheticQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    category: QuestionCategory
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    evidence_object_ids: list[str]
    evidence_visibility: list["EvidenceObjectVisibility"]
    image_filename: str
    image_sha256: str
    generation_seed: int
    scene_id: str
    review_status: SyntheticReviewStatus = "pending"
    rejection_reason: str | None = None
    review_history: list["SyntheticReferenceReview"] = Field(default_factory=list)


class EvidenceObjectVisibility(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    object_type: str
    present: bool
    visible: bool


class SyntheticReferenceReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str
    reviewed_at: datetime
    decision: Literal["approved", "rejected", "edited"]
    notes: str
    evidence_checked: bool
    rejection_reason: str | None = None
    previous_reference_answer: str | None = None
    updated_reference_answer: str | None = None


def _validate_reviewer_id(value: str) -> str:
    value = value.strip()
    if len(value) < 2:
        raise ValueError("Reviewer identifier must contain at least two characters.")
    return value


def _validate_review_notes(value: str) -> str:
    value = value.strip()
    if len(value) < 20 or len(value.split()) < 4:
        raise ValueError(
            "Review notes must contain at least four words and 20 characters."
        )
    return value


class SyntheticReferenceReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    reviewer_id: str = Field(min_length=2, max_length=100)
    notes: str = Field(min_length=20, max_length=1000)
    evidence_checked: bool = False

    @field_validator("reviewer_id")
    @classmethod
    def reviewer_id_must_not_be_blank(cls, value: str) -> str:
        return _validate_reviewer_id(value)

    @field_validator("notes")
    @classmethod
    def notes_must_be_meaningful(cls, value: str) -> str:
        return _validate_review_notes(value)

    @model_validator(mode="after")
    def approval_requires_evidence_check(self) -> "SyntheticReferenceReviewRequest":
        if self.decision == "approve" and not self.evidence_checked:
            raise ValueError("Evidence must be checked before approval.")
        return self


class SyntheticReferenceEditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_answer: str = Field(min_length=1, max_length=1000)
    reviewer_id: str = Field(min_length=2, max_length=100)
    notes: str = Field(min_length=20, max_length=1000)

    @field_validator("reference_answer")
    @classmethod
    def reference_answer_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Reference answer must not be blank.")
        return value

    @field_validator("reviewer_id")
    @classmethod
    def reviewer_id_must_not_be_blank(cls, value: str) -> str:
        return _validate_reviewer_id(value)

    @field_validator("notes")
    @classmethod
    def notes_must_be_meaningful(cls, value: str) -> str:
        return _validate_review_notes(value)


class SyntheticSceneSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    scene_id: str
    image_family_id: str
    image_family_name: str
    application_scenario: str
    scene_type: str
    safety_context: str
    image_filename: str
    seed: int
    question_count: int
    pending_count: int
    approved_count: int
    rejected_count: int


class SyntheticReviewHistoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    scene_id: str
    question_id: str
    question: str
    reference_answer: str
    review: SyntheticReferenceReview


class SyntheticApprovedReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    scene_id: str
    image_family_name: str
    application_scenario: str
    image_url: str
    question: SyntheticQuestion


class SyntheticWorker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    position: Position
    wears_helmet: bool
    wears_safety_vest: bool
    visible: bool


class SyntheticFireExtinguisher(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    position: FireExtinguisherPosition
    visible: bool


class SyntheticSafetyHazard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    hazard_type: HazardType
    position: Position
    visible: bool


class SyntheticSceneMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = 2
    generator: Literal["visionloop_industrial_safety_pillow"] = (
        "visionloop_industrial_safety_pillow"
    )
    image_family_id: str
    image_family_name: str
    application_scenario: str
    scene_type: str
    safety_context: str
    batch_id: str
    scene_id: str
    seed: int
    scene_index: int
    image_filename: str
    image_sha256: str
    image_width: int
    image_height: int
    workers: list[SyntheticWorker]
    fire_extinguishers: list[SyntheticFireExtinguisher]
    hazards: list[SyntheticSafetyHazard]
    questions: list[SyntheticQuestion]


class SyntheticSceneResult(BaseModel):
    metadata: SyntheticSceneMetadata
    metadata_url: str
    image_url: str


class SyntheticBatchResponse(BaseModel):
    dataset: Literal["industrial_safety"] = "industrial_safety"
    batch_id: str
    seed: int
    count: int
    scenes: list[SyntheticSceneResult]


def _default_scene_spec(seed: int, scene_index: int) -> SyntheticSceneSpec:
    rng = random.Random((seed + 1) * 1_000_003 + scene_index)
    worker_count = 1 + (seed + scene_index) % len(POSITION_ORDER)
    worker_positions = rng.sample(POSITION_ORDER, worker_count)
    workers = [
        WorkerSpec(
            position=position,
            wears_helmet=rng.choice((True, False)),
            wears_safety_vest=rng.choice((True, False)),
            visible=rng.choice((True, True, True, False)),
        )
        for position in worker_positions
    ]
    visible_workers = [worker for worker in workers if worker.visible]
    if visible_workers:
        visible_workers[0].wears_helmet = True
        visible_workers[0].wears_safety_vest = True

    extinguisher_count = (seed + scene_index) % 3
    extinguisher_positions = rng.sample(("left", "right"), extinguisher_count)
    fire_extinguishers = [
        FireExtinguisherSpec(
            position=position,
            visible=rng.choice((True, True, True, False)),
        )
        for position in extinguisher_positions
    ]

    hazard_count = (seed + scene_index + 1) % 3
    hazard_positions = rng.sample(POSITION_ORDER, hazard_count)
    hazard_types = list(HAZARD_LABELS)
    hazards = [
        SafetyHazardSpec(
            hazard_type=rng.choice(hazard_types),
            position=position,
            visible=rng.choice((True, True, True, False)),
        )
        for position in hazard_positions
    ]
    return SyntheticSceneSpec(
        workers=workers,
        fire_extinguishers=fire_extinguishers,
        hazards=hazards,
    )


def _batch_id(request: SyntheticGenerationRequest) -> str:
    if request.scene_specs is None:
        variation_data = "seeded_default_variations"
    else:
        variation_data = json.dumps(
            [scene.model_dump(mode="json") for scene in request.scene_specs],
            sort_keys=True,
            separators=(",", ":"),
        )
    fingerprint = hashlib.sha256(variation_data.encode("utf-8")).hexdigest()[:12]
    return (
        f"v{GENERATOR_VERSION}-seed-{request.seed}-count-{request.count}-{fingerprint}"
    )


def _questions_for_scene(
    workers: list[SyntheticWorker],
    extinguishers: list[SyntheticFireExtinguisher],
    hazards: list[SyntheticSafetyHazard],
    scene_id: str,
    image_filename: str,
    image_sha256: str,
    seed: int,
) -> list[SyntheticQuestion]:
    visible_workers = [worker for worker in workers if worker.visible]
    visible_extinguishers = [
        item for item in extinguishers if item.visible
    ]
    visible_hazards = [hazard for hazard in hazards if hazard.visible]

    evidence_objects = [
        EvidenceObjectVisibility(
            object_id=worker.object_id,
            object_type="worker",
            present=True,
            visible=worker.visible,
        )
        for worker in workers
    ]
    evidence_objects.extend(
        EvidenceObjectVisibility(
            object_id=f"{worker.object_id}:hard_hat",
            object_type="hard_hat",
            present=worker.wears_helmet,
            visible=worker.visible,
        )
        for worker in workers
    )
    evidence_objects.extend(
        EvidenceObjectVisibility(
            object_id=f"{worker.object_id}:safety_vest",
            object_type="safety_vest",
            present=worker.wears_safety_vest,
            visible=worker.visible,
        )
        for worker in workers
    )
    evidence_objects.extend(
        EvidenceObjectVisibility(
            object_id=item.object_id,
            object_type="fire_extinguisher",
            present=True,
            visible=item.visible,
        )
        for item in extinguishers
    )
    evidence_objects.extend(
        EvidenceObjectVisibility(
            object_id=hazard.object_id,
            object_type=hazard.hazard_type,
            present=True,
            visible=hazard.visible,
        )
        for hazard in hazards
    )
    questions: list[SyntheticQuestion] = []

    def add_question(
        category: QuestionCategory,
        question: str,
        reference_answer: str,
        evidence: list[EvidenceObjectVisibility],
    ) -> None:
        question_id = f"{scene_id}-q-{len(questions) + 1:03d}"
        questions.append(
            SyntheticQuestion(
                question_id=question_id,
                category=category,
                question=question,
                reference_answer=reference_answer,
                evidence_object_ids=[item.object_id for item in evidence],
                evidence_visibility=evidence,
                image_filename=image_filename,
                image_sha256=image_sha256,
                generation_seed=seed,
                scene_id=scene_id,
            )
        )

    worker_evidence = [
        item for item in evidence_objects if item.object_type == "worker"
    ]
    hard_hat_evidence = [
        item for item in evidence_objects if item.object_type == "hard_hat"
    ]
    vest_evidence = [
        item for item in evidence_objects if item.object_type == "safety_vest"
    ]
    extinguisher_evidence = [
        item for item in evidence_objects if item.object_type == "fire_extinguisher"
    ]
    hazard_evidence = [
        item for item in evidence_objects
        if item.object_type in HAZARD_LABELS
    ]

    add_question(
        "workers",
        "How many workers are visible?",
        str(len(visible_workers)),
        worker_evidence,
    )
    add_question(
        "personal_protective_equipment",
        "How many visible workers are wearing hard hats?",
        str(sum(item.present and item.visible for item in hard_hat_evidence)),
        hard_hat_evidence,
    )
    add_question(
        "personal_protective_equipment",
        "How many visible workers are wearing safety vests?",
        str(sum(item.present and item.visible for item in vest_evidence)),
        vest_evidence,
    )
    add_question(
        "fire_safety",
        "How many fire extinguishers are visible?",
        str(len(visible_extinguishers)),
        extinguisher_evidence,
    )
    add_question(
        "hazards",
        "How many safety hazards are visible?",
        str(len(visible_hazards)),
        hazard_evidence,
    )
    add_question(
        "fire_safety",
        "Where are the visible fire extinguishers positioned?",
        (
            ", ".join(
                item.position
                for item in sorted(
                    visible_extinguishers,
                    key=lambda item: POSITION_ORDER.index(item.position),
                )
            )
            if visible_extinguishers
            else "none"
        ),
        extinguisher_evidence,
    )
    for hazard in visible_hazards:
        add_question(
            "hazards",
            f"Which safety hazard is visible in the {hazard.position} area?",
            HAZARD_LABELS[hazard.hazard_type],
            [item for item in hazard_evidence if item.object_id == hazard.object_id],
        )
    return questions


def _draw_worker(
    draw: ImageDraw.ImageDraw,
    worker: SyntheticWorker,
) -> None:
    if not worker.visible:
        return

    x = {"left": 210, "center": 480, "right": 750}[worker.position]
    draw.line((x - 11, 455, x - 22, 548), fill="#263746", width=16)
    draw.line((x + 11, 455, x + 23, 548), fill="#263746", width=16)
    draw.line((x - 22, 548, x - 38, 557), fill="#171f26", width=12)
    draw.line((x + 23, 548, x + 38, 557), fill="#171f26", width=12)
    draw.line((x - 23, 378, x - 49, 452), fill="#d2a27b", width=12)
    draw.line((x + 23, 378, x + 49, 452), fill="#d2a27b", width=12)

    shirt_color = "#f4c928" if worker.wears_safety_vest else "#31506a"
    draw.rounded_rectangle(
        (x - 28, 365, x + 28, 462),
        radius=7,
        fill=shirt_color,
        outline="#24343c",
        width=3,
    )
    if worker.wears_safety_vest:
        draw.rectangle((x - 6, 369, x + 6, 459), fill="#d5aa1e")
        draw.line((x - 24, 418, x + 24, 418), fill="#f3f0d7", width=7)
        draw.line((x - 24, 438, x + 24, 438), fill="#f3f0d7", width=5)

    draw.ellipse((x - 19, 321, x + 19, 360), fill="#d8a57e", outline="#483b34")
    if worker.wears_helmet:
        draw.pieslice((x - 26, 310, x + 26, 349), 180, 360, fill="#f2bc27")
        draw.rectangle((x - 27, 331, x + 27, 340), fill="#dda81f")
        draw.line((x - 18, 322, x + 18, 322), fill="#fff0a3", width=3)
    else:
        draw.pieslice((x - 20, 316, x + 20, 342), 180, 360, fill="#302b28")

def _draw_fire_extinguisher(
    draw: ImageDraw.ImageDraw,
    extinguisher: SyntheticFireExtinguisher,
    font: ImageFont.ImageFont,
) -> None:
    if not extinguisher.visible:
        return
    x = {"left": 95, "right": 865}[extinguisher.position]
    draw.line((x + 17, 337, x + 29, 324, x + 31, 375), fill="#242a2c", width=5)
    draw.arc((x - 14, 319, x + 17, 346), 180, 355, fill="#22282a", width=5)
    draw.rounded_rectangle(
        (x - 24, 339, x + 24, 423),
        radius=10,
        fill="#d52c2c",
        outline="#6d1b1b",
        width=4,
    )
    draw.rectangle((x - 17, 359, x + 17, 390), fill="#f6eee1")
    draw.text((x - 15, 365), "FIRE", fill="#9e2020", font=font)
    draw.text((x - 13, 386), "EXT", fill="#9e2020", font=font)
    draw.text((x - 23, 429), extinguisher.position.upper(), fill="#edf1ef", font=font)


def _draw_hazard(
    draw: ImageDraw.ImageDraw,
    hazard: SyntheticSafetyHazard,
    font: ImageFont.ImageFont,
) -> None:
    if not hazard.visible:
        return
    x = {"left": 340, "center": 480, "right": 620}[hazard.position]
    if hazard.hazard_type == "oil_spill":
        draw.ellipse((x - 55, 594, x + 48, 637), fill="#8d632a", outline="#3d3424", width=3)
        draw.ellipse((x - 26, 583, x + 35, 630), fill="#a77a31", outline="#3d3424", width=2)
        label = "OIL SPILL"
    elif hazard.hazard_type == "exposed_cable":
        draw.line(
            (x - 54, 610, x - 26, 594, x - 8, 625, x + 13, 596, x + 49, 617),
            fill="#202327",
            width=11,
            joint="curve",
        )
        draw.ellipse((x - 61, 604, x - 49, 616), fill="#d94a3f")
        draw.ellipse((x + 43, 611, x + 55, 623), fill="#d94a3f")
        label = "EXPOSED CABLE"
    else:
        draw.rectangle((x - 49, 574, x + 5, 622), fill="#a16b3f", outline="#46382b", width=3)
        draw.rectangle((x + 2, 587, x + 50, 622), fill="#875631", outline="#46382b", width=3)
        draw.line((x - 49, 597, x + 5, 597), fill="#d1a26d", width=4)
        draw.line((x + 2, 604, x + 50, 604), fill="#d1a26d", width=4)
        label = "BLOCKED AISLE"
    draw.text((x - 47, 649), label, fill="#f6f1dc", font=font)


def _render_scene(
    workers: list[SyntheticWorker],
    extinguishers: list[SyntheticFireExtinguisher],
    hazards: list[SyntheticSafetyHazard],
) -> bytes:
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "#cbd5d7")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    draw.rectangle((0, 0, IMAGE_WIDTH, 54), fill="#263b46")
    draw.text((24, 20), "INDUSTRIAL SAFETY INSPECTION", fill="#ffffff", font=font)
    draw.rectangle((0, 55, IMAGE_WIDTH, 430), fill="#cbd5d7")
    for beam_y in (100, 220):
        draw.rectangle((25, beam_y, IMAGE_WIDTH - 25, beam_y + 12), fill="#708188")
    for x in (70, 355, 640):
        draw.rectangle((x, 130, x + 190, 250), fill="#9fb4ba", outline="#65777c", width=5)
        draw.line((x + 95, 132, x + 95, 248), fill="#65777c", width=4)
        draw.line((x + 2, 190, x + 188, 190), fill="#65777c", width=4)
    draw.rectangle((0, 430, IMAGE_WIDTH, IMAGE_HEIGHT), fill="#68767b")
    for y in (470, 520, 570, 620):
        draw.line((0, y, IMAGE_WIDTH, y), fill="#78868a", width=2)
    for x in range(0, IMAGE_WIDTH + 1, 120):
        draw.line((x, 430, x - 80, IMAGE_HEIGHT), fill="#748186", width=2)

    draw.rectangle((360, 280, 600, 425), fill="#66767b", outline="#3e4c51", width=5)
    draw.rectangle((385, 302, 575, 390), fill="#88989b", outline="#3e4c51", width=3)
    draw.ellipse((392, 400, 435, 443), fill="#29373e")
    draw.ellipse((525, 400, 568, 443), fill="#29373e")
    for hazard in hazards:
        _draw_hazard(draw, hazard, font)
    for extinguisher in extinguishers:
        _draw_fire_extinguisher(draw, extinguisher, font)
    for worker in workers:
        _draw_worker(draw, worker)

    output = BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def _write_once(path: Path, contents: bytes) -> None:
    try:
        with path.open("xb") as output_file:
            output_file.write(contents)
            output_file.flush()
    except FileExistsError:
        if path.read_bytes() != contents:
            raise FileExistsError(
                f"Existing synthetic output differs from requested scene: {path.name}"
            )


def _safe_scene_paths(
    output_directory: Path,
    batch_id: str,
    scene_id: str,
) -> tuple[Path, Path]:
    if not re.fullmatch(
        r"v[1-9]\d*-seed-\d+-count-[1-9]\d*-[a-f0-9]{12}",
        batch_id,
    ):
        raise InvalidSyntheticIdentifier("Invalid synthetic batch identifier.")
    if not re.fullmatch(r"scene-\d{4}", scene_id):
        raise InvalidSyntheticIdentifier("Invalid synthetic scene identifier.")
    batch_directory = output_directory / batch_id
    return (
        batch_directory / f"{scene_id}.json",
        batch_directory / f"{scene_id}.png",
    )


def generate_synthetic_dataset(
    request: SyntheticGenerationRequest,
    output_directory: Path,
) -> SyntheticBatchResponse:
    batch_id = _batch_id(request)
    batch_directory = output_directory / batch_id
    batch_directory.mkdir(parents=True, exist_ok=True)
    scene_results = []

    for scene_index in range(request.count):
        spec = (
            request.scene_specs[scene_index]
            if request.scene_specs is not None
            else _default_scene_spec(request.seed, scene_index)
        )
        scene_id = f"scene-{scene_index:04d}"
        workers = [
            SyntheticWorker(
                object_id=f"worker-{index:02d}",
                **worker.model_dump(),
            )
            for index, worker in enumerate(spec.workers, start=1)
        ]
        extinguishers = [
            SyntheticFireExtinguisher(
                object_id=f"extinguisher-{index:02d}",
                **item.model_dump(),
            )
            for index, item in enumerate(spec.fire_extinguishers, start=1)
        ]
        hazards = [
            SyntheticSafetyHazard(
                object_id=f"hazard-{index:02d}",
                **item.model_dump(),
            )
            for index, item in enumerate(spec.hazards, start=1)
        ]
        image_bytes = _render_scene(workers, extinguishers, hazards)
        image_filename = f"{scene_id}.png"
        image_sha256 = hashlib.sha256(image_bytes).hexdigest()
        family = IMAGE_FAMILY_REGISTRY["industrial_safety"]
        metadata = SyntheticSceneMetadata(
            image_family_id=family.family_id,
            image_family_name=family.image_family_name,
            application_scenario=family.application_scenario,
            scene_type=family.scene_type,
            safety_context=family.safety_context,
            batch_id=batch_id,
            scene_id=scene_id,
            seed=request.seed,
            scene_index=scene_index,
            image_filename=image_filename,
            image_sha256=image_sha256,
            image_width=IMAGE_WIDTH,
            image_height=IMAGE_HEIGHT,
            workers=workers,
            fire_extinguishers=extinguishers,
            hazards=hazards,
            questions=_questions_for_scene(
                workers,
                extinguishers,
                hazards,
                scene_id,
                image_filename,
                image_sha256,
                request.seed,
            ),
        )
        metadata_bytes = (
            json.dumps(
                metadata.model_dump(mode="json"),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        metadata_path, image_path = _safe_scene_paths(
            output_directory,
            batch_id,
            scene_id,
        )

        if is_supabase_enabled():
            existing_scene = sb_read_synthetic_scene(
                "industrial_safety", batch_id, scene_id
            )
            if existing_scene is not None:
                if existing_scene.get("image_sha256") != metadata.image_sha256:
                    raise FileExistsError(
                        f"Existing synthetic output differs from requested scene: {image_filename}"
                    )
            else:
                sb_save_synthetic_scene(
                    "industrial_safety",
                    metadata.model_dump(mode="json"),
                    image_bytes,
                    GENERATOR_VERSION,
                )
        else:
            for path, contents in (
                (metadata_path, metadata_bytes),
                (image_path, image_bytes),
            ):
                if path.exists() and path.read_bytes() != contents:
                    raise FileExistsError(
                        f"Existing synthetic output differs from requested scene: {path.name}"
                    )
            _write_once(metadata_path, metadata_bytes)
            _write_once(image_path, image_bytes)

        route_base = f"/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}"
        scene_results.append(
            SyntheticSceneResult(
                metadata=metadata,
                metadata_url=route_base,
                image_url=f"{route_base}/image",
            )
        )

    return SyntheticBatchResponse(
        batch_id=batch_id,
        seed=request.seed,
        count=request.count,
        scenes=scene_results,
    )


def load_synthetic_scene(
    output_directory: Path,
    batch_id: str,
    scene_id: str,
) -> SyntheticSceneMetadata:
    metadata_path, _ = _safe_scene_paths(output_directory, batch_id, scene_id)
    if is_supabase_enabled():
        raw_metadata = sb_read_synthetic_scene("industrial_safety", batch_id, scene_id)
        if raw_metadata is None:
            raise FileNotFoundError(f"Synthetic scene not found: {batch_id}/{scene_id}")
        return SyntheticSceneMetadata.model_validate(
            _upgrade_scene_metadata(raw_metadata)
        )
    raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return SyntheticSceneMetadata.model_validate(
        _upgrade_scene_metadata(raw_metadata)
    )


def read_synthetic_scene_image(
    output_directory: Path,
    batch_id: str,
    scene_id: str,
) -> bytes:
    _, image_path = _safe_scene_paths(output_directory, batch_id, scene_id)
    if is_supabase_enabled():
        dataset_family = (
            "road_traffic_safety"
            if output_directory.name == "synthetic_road_traffic_safety"
            else "industrial_safety"
        )
        return sb_download_synthetic_image(dataset_family, batch_id, scene_id)
    return image_path.read_bytes()


def _legacy_evidence_visibility(
    scene_data: dict,
    question_data: dict,
) -> list[EvidenceObjectVisibility]:
    category = question_data.get("category")
    question_text = question_data.get("question", "").lower()
    evidence: list[EvidenceObjectVisibility] = []

    if category == "workers":
        evidence.extend(
            EvidenceObjectVisibility(
                object_id=item["object_id"],
                object_type="worker",
                present=True,
                visible=item["visible"],
            )
            for item in scene_data.get("workers", [])
        )
    elif category == "personal_protective_equipment":
        if "hard hat" in question_text:
            object_type = "hard_hat"
            attribute = "wears_helmet"
        else:
            object_type = "safety_vest"
            attribute = "wears_safety_vest"
        evidence.extend(
            EvidenceObjectVisibility(
                object_id=f'{item["object_id"]}:{object_type}',
                object_type=object_type,
                present=item[attribute],
                visible=item["visible"],
            )
            for item in scene_data.get("workers", [])
        )
    elif category == "fire_safety":
        evidence.extend(
            EvidenceObjectVisibility(
                object_id=item["object_id"],
                object_type="fire_extinguisher",
                present=True,
                visible=item["visible"],
            )
            for item in scene_data.get("fire_extinguishers", [])
        )
    elif category == "hazards":
        hazard_items = scene_data.get("hazards", [])
        position_match = re.search(r"in the (left|center|right) area", question_text)
        if position_match:
            hazard_items = [
                item for item in hazard_items
                if item["position"] == position_match.group(1)
            ]
        evidence.extend(
            EvidenceObjectVisibility(
                object_id=item["object_id"],
                object_type=item["hazard_type"],
                present=True,
                visible=item["visible"],
            )
            for item in hazard_items
        )
    return evidence


def _upgrade_scene_metadata(scene_data: dict) -> dict:
    scene_data = json.loads(json.dumps(scene_data))
    family_id = scene_data.get("image_family_id", "industrial_safety")
    family = IMAGE_FAMILY_REGISTRY.get(family_id)
    if family is None:
        raise ValueError(f"Unregistered synthetic image family: {family_id}")

    scene_data["schema_version"] = 2
    for field_name in (
        "image_family_id",
        "image_family_name",
        "application_scenario",
        "scene_type",
        "safety_context",
    ):
        family_attribute = "family_id" if field_name == "image_family_id" else field_name
        scene_data.setdefault(field_name, getattr(family, family_attribute))

    for index, question_data in enumerate(scene_data.get("questions", []), start=1):
        question_data.setdefault(
            "question_id",
            f'{scene_data["scene_id"]}-q-{index:03d}',
        )
        if not question_data.get("evidence_visibility"):
            question_data["evidence_visibility"] = [
                item.model_dump()
                for item in _legacy_evidence_visibility(scene_data, question_data)
            ]
            question_data["evidence_object_ids"] = [
                item["object_id"] for item in question_data["evidence_visibility"]
            ]
        question_data.setdefault("image_filename", scene_data["image_filename"])
        question_data.setdefault("image_sha256", scene_data["image_sha256"])
        question_data.setdefault("generation_seed", scene_data["seed"])
        question_data.setdefault("scene_id", scene_data["scene_id"])

        review_history = question_data.get("review_history") or []
        question_data["review_history"] = review_history
        if review_history:
            latest_review = review_history[-1]
            if (
                latest_review.get("decision") == "approved"
                and not latest_review.get("evidence_checked")
            ):
                raise ValueError("Approved review entry is missing evidence confirmation.")
            question_data["review_status"] = (
                "pending"
                if latest_review["decision"] == "edited"
                else latest_review["decision"]
            )
            question_data["rejection_reason"] = (
                latest_review.get("rejection_reason")
                or (
                    latest_review["notes"]
                    if latest_review["decision"] == "rejected"
                    else None
                )
            )
        else:
            question_data["review_status"] = "pending"
            question_data["rejection_reason"] = None

    return scene_data


def save_synthetic_scene_metadata(
    output_directory: Path,
    metadata: SyntheticSceneMetadata,
) -> None:
    if is_supabase_enabled():
        _safe_scene_paths(output_directory, metadata.batch_id, metadata.scene_id)
        sb_save_synthetic_scene_metadata(
            "industrial_safety",
            metadata.model_dump(mode="json"),
        )
        return
    metadata_path, _ = _safe_scene_paths(
        output_directory,
        metadata.batch_id,
        metadata.scene_id,
    )
    serialized = (
        json.dumps(
            metadata.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    temporary_path = metadata_path.with_name(
        f".{metadata_path.name}.{uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("xb") as output_file:
            output_file.write(serialized)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, metadata_path)
    finally:
        if temporary_path.exists():
            with suppress(OSError):
                temporary_path.unlink()


def list_synthetic_scenes(output_directory: Path) -> list[SyntheticSceneMetadata]:
    if is_supabase_enabled():
        return [
            SyntheticSceneMetadata.model_validate(_upgrade_scene_metadata(item))
            for item in sb_list_synthetic_scenes("industrial_safety")
        ]
    if not output_directory.exists():
        return []
    scenes = []
    for batch_directory in sorted(output_directory.iterdir()):
        if not batch_directory.is_dir():
            continue
        if not re.fullmatch(
            r"v[1-9]\d*-seed-\d+-count-[1-9]\d*-[a-f0-9]{12}",
            batch_directory.name,
        ):
            continue
        for metadata_path in sorted(batch_directory.glob("scene-*.json")):
            scene_id = metadata_path.stem
            if not re.fullmatch(r"scene-\d{4}", scene_id):
                continue
            scenes.append(
                load_synthetic_scene(
                    output_directory,
                    batch_directory.name,
                    scene_id,
                )
            )
    return scenes


def review_synthetic_reference(
    metadata: SyntheticSceneMetadata,
    question_id: str,
    request: SyntheticReferenceReviewRequest,
) -> SyntheticSceneMetadata:
    updated_metadata = metadata.model_copy(deep=True)
    question = next(
        (
            item
            for item in updated_metadata.questions
            if item.question_id == question_id
        ),
        None,
    )
    if question is None:
        raise SyntheticQuestionNotFound(question_id)
    if request.decision == "approve" and not request.evidence_checked:
        raise ValueError("Evidence must be checked before approval.")

    decision = "approved" if request.decision == "approve" else "rejected"
    rejection_reason = request.notes if decision == "rejected" else None
    question.review_history.append(
        SyntheticReferenceReview(
            reviewer_id=request.reviewer_id,
            reviewed_at=datetime.now(timezone.utc),
            decision=decision,
            notes=request.notes,
            evidence_checked=request.evidence_checked,
            rejection_reason=rejection_reason,
        )
    )
    question.review_status = decision
    question.rejection_reason = rejection_reason
    return updated_metadata


def edit_synthetic_reference(
    metadata: SyntheticSceneMetadata,
    question_id: str,
    request: SyntheticReferenceEditRequest,
) -> SyntheticSceneMetadata:
    updated_metadata = metadata.model_copy(deep=True)
    question = next(
        (
            item
            for item in updated_metadata.questions
            if item.question_id == question_id
        ),
        None,
    )
    if question is None:
        raise SyntheticQuestionNotFound(question_id)
    if question.review_status == "approved":
        raise ApprovedReferenceEditError(
            "Approved references cannot be edited directly. Reject the reference first before correcting it."
        )
    if request.reference_answer == question.reference_answer.strip():
        raise ValueError(
            "Updated reference answer must differ from the current reference answer."
        )

    previous_answer = question.reference_answer
    question.reference_answer = request.reference_answer
    question.review_status = "pending"
    question.rejection_reason = None
    question.review_history.append(
        SyntheticReferenceReview(
            reviewer_id=request.reviewer_id,
            reviewed_at=datetime.now(timezone.utc),
            decision="edited",
            notes=request.notes,
            evidence_checked=False,
            rejection_reason=None,
            previous_reference_answer=previous_answer,
            updated_reference_answer=request.reference_answer,
        )
    )
    return updated_metadata


def list_synthetic_scene_summaries(
    output_directory: Path,
) -> list[SyntheticSceneSummary]:
    summaries = []
    for metadata in list_synthetic_scenes(output_directory):
        statuses = [question.review_status for question in metadata.questions]
        summaries.append(
            SyntheticSceneSummary(
                batch_id=metadata.batch_id,
                scene_id=metadata.scene_id,
                image_family_id=metadata.image_family_id,
                image_family_name=metadata.image_family_name,
                application_scenario=metadata.application_scenario,
                scene_type=metadata.scene_type,
                safety_context=metadata.safety_context,
                image_filename=metadata.image_filename,
                seed=metadata.seed,
                question_count=len(metadata.questions),
                pending_count=statuses.count("pending"),
                approved_count=statuses.count("approved"),
                rejected_count=statuses.count("rejected"),
            )
        )
    return summaries


def list_image_families() -> list[ImageFamilyDefinition]:
    return list(IMAGE_FAMILY_REGISTRY.values())


def list_approved_synthetic_references(
    output_directory: Path,
) -> list[SyntheticApprovedReference]:
    references = []
    for metadata in list_synthetic_scenes(output_directory):
        for question in metadata.questions:
            if (
                question.review_status != "approved"
                or not question.review_history
                or question.review_history[-1].decision != "approved"
                or not question.review_history[-1].evidence_checked
            ):
                continue
            references.append(
                SyntheticApprovedReference(
                    batch_id=metadata.batch_id,
                    scene_id=metadata.scene_id,
                    image_family_name=metadata.image_family_name,
                    application_scenario=metadata.application_scenario,
                    image_url=(
                        "/synthetic-datasets/industrial-safety/"
                        f"{metadata.batch_id}/{metadata.scene_id}/image"
                    ),
                    question=question,
                )
            )
    return references


def list_synthetic_review_history(
    output_directory: Path,
) -> list[SyntheticReviewHistoryItem]:
    history = []
    for metadata in list_synthetic_scenes(output_directory):
        for question in metadata.questions:
            for review in question.review_history:
                history.append(
                    SyntheticReviewHistoryItem(
                        batch_id=metadata.batch_id,
                        scene_id=metadata.scene_id,
                        question_id=question.question_id,
                        question=question.question,
                        reference_answer=question.reference_answer,
                        review=review,
                    )
                )
    history.sort(key=lambda item: item.review.reviewed_at, reverse=True)
    return history
