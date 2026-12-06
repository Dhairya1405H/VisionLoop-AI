from __future__ import annotations

import hashlib
import json
import os
import random
import re
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from backend.supabase_storage import (
    is_supabase_enabled,
    sb_list_synthetic_scenes,
    sb_read_synthetic_scene,
    sb_save_synthetic_scene,
    sb_save_synthetic_scene_metadata,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.synthetic_industrial_safety import (
    IMAGE_FAMILY_REGISTRY,
    EvidenceObjectVisibility,
    InvalidSyntheticIdentifier,
    QuestionCategory,
    SyntheticApprovedReference,
    SyntheticQuestion,
    SyntheticQuestionNotFound,
    SyntheticReferenceEditRequest,
    SyntheticReferenceReviewRequest,
    SyntheticReviewHistoryItem,
    SyntheticSceneSummary,
    _safe_scene_paths,
    _write_once,
    edit_synthetic_reference,
    review_synthetic_reference,
)


ROAD_TRAFFIC_GENERATOR_VERSION = 1
IMAGE_WIDTH = 960
IMAGE_HEIGHT = 680

Lane = Literal["left_lane", "center_lane", "right_lane"]
VehicleType = Literal["car", "truck", "bus", "motorcycle"]
VehicleColor = Literal["red", "blue", "white", "yellow", "silver"]
PedestrianLocation = Literal["left_crosswalk", "center_crosswalk", "right_sidewalk"]
SignalState = Literal["red", "yellow", "green"]
SidePosition = Literal["left", "right"]
RoadSignType = Literal["stop_sign", "speed_limit_40", "pedestrian_crossing", "no_entry"]
LaneMarkingStyle = Literal[
    "solid_white",
    "dashed_yellow",
    "double_yellow",
    "crosswalk_stripes",
]
RoadHazardType = Literal[
    "pothole",
    "construction_cone",
    "fallen_debris",
    "water_puddle",
]

LANE_ORDER = ("left_lane", "center_lane", "right_lane")
LANE_LABELS = {
    "left_lane": "left lane",
    "center_lane": "center lane",
    "right_lane": "right lane",
}
SIGN_LABELS = {
    "stop_sign": "stop sign",
    "speed_limit_40": "speed limit 40",
    "pedestrian_crossing": "pedestrian crossing",
    "no_entry": "no entry",
}
MARKING_LABELS = {
    "solid_white": "solid white",
    "dashed_yellow": "dashed yellow",
    "double_yellow": "double yellow",
    "crosswalk_stripes": "crosswalk stripes",
}
ROAD_HAZARD_LABELS = {
    "pothole": "pothole",
    "construction_cone": "construction cone",
    "fallen_debris": "fallen debris",
    "water_puddle": "water puddle",
}
VEHICLE_HEX = {
    "red": "#d83c3c",
    "blue": "#3a78d8",
    "white": "#eef2f6",
    "yellow": "#ebc22e",
    "silver": "#aab5c2",
}


class VehicleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_type: VehicleType
    color: VehicleColor
    lane: Lane
    visible: bool = True


class PedestrianSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: PedestrianLocation
    crossing: bool = True
    visible: bool = True


class TrafficSignalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: SignalState
    position: SidePosition = "right"
    visible: bool = True


class RoadSignSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sign_type: RoadSignType
    position: SidePosition
    visible: bool = True


class LaneMarkingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    style: LaneMarkingStyle
    visible: bool = True


class RoadHazardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hazard_type: RoadHazardType
    lane: Lane
    visible: bool = True


class RoadTrafficSceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicles: list[VehicleSpec] = Field(default_factory=list, max_length=3)
    pedestrians: list[PedestrianSpec] = Field(default_factory=list, max_length=3)
    traffic_signal: TrafficSignalSpec | None = None
    road_signs: list[RoadSignSpec] = Field(default_factory=list, max_length=2)
    lane_markings: LaneMarkingSpec = Field(
        default_factory=lambda: LaneMarkingSpec(style="dashed_yellow", visible=True)
    )
    road_hazards: list[RoadHazardSpec] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def positions_must_be_unique(self) -> "RoadTrafficSceneSpec":
        groups = (
            [v.lane for v in self.vehicles],
            [p.location for p in self.pedestrians],
            [s.position for s in self.road_signs],
            [h.lane for h in self.road_hazards],
        )
        if any(len(items) != len(set(items)) for items in groups):
            raise ValueError("Objects of the same type must use unique positions/lanes.")
        return self


class RoadTrafficGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=5, ge=1, le=50)
    seed: int = Field(default=2026, ge=0, le=2_147_483_647)
    scene_specs: list[RoadTrafficSceneSpec] | None = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def explicit_scenes_must_match_count(self) -> "RoadTrafficGenerationRequest":
        if self.scene_specs is not None and len(self.scene_specs) != self.count:
            raise ValueError("scene_specs must contain exactly count scene definitions.")
        return self


class SyntheticVehicle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    vehicle_type: VehicleType
    color: VehicleColor
    lane: Lane
    visible: bool


class SyntheticPedestrian(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    location: PedestrianLocation
    crossing: bool
    visible: bool


class SyntheticTrafficSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    state: SignalState
    position: SidePosition
    visible: bool


class SyntheticRoadSign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    sign_type: RoadSignType
    position: SidePosition
    visible: bool


class SyntheticLaneMarking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    style: LaneMarkingStyle
    visible: bool


class SyntheticRoadHazard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_id: str
    hazard_type: RoadHazardType
    lane: Lane
    visible: bool


class RoadTrafficSceneMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = 2
    generator: Literal["visionloop_road_traffic_pillow"] = (
        "visionloop_road_traffic_pillow"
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
    vehicles: list[SyntheticVehicle]
    pedestrians: list[SyntheticPedestrian]
    traffic_signal: SyntheticTrafficSignal | None
    road_signs: list[SyntheticRoadSign]
    lane_markings: SyntheticLaneMarking
    road_hazards: list[SyntheticRoadHazard]
    questions: list[SyntheticQuestion]


class RoadTrafficSceneResult(BaseModel):
    metadata: RoadTrafficSceneMetadata
    metadata_url: str
    image_url: str


class RoadTrafficBatchResponse(BaseModel):
    dataset: Literal["road_traffic_safety"] = "road_traffic_safety"
    batch_id: str
    seed: int
    count: int
    scenes: list[RoadTrafficSceneResult]


def _default_road_traffic_spec(seed: int, scene_index: int) -> RoadTrafficSceneSpec:
    rng = random.Random((seed + 7) * 1_000_033 + scene_index)
    vehicle_count = 1 + (seed + scene_index) % len(LANE_ORDER)
    vehicle_lanes = rng.sample(LANE_ORDER, vehicle_count)
    vehicles = [
        VehicleSpec(
            vehicle_type=rng.choice(("car", "truck", "bus", "motorcycle")),
            color=rng.choice(tuple(VEHICLE_HEX.keys())),
            lane=lane,
            visible=rng.choice((True, True, True, False)),
        )
        for lane in vehicle_lanes
    ]

    ped_count = (seed + scene_index) % 3
    ped_locations = rng.sample(
        ("left_crosswalk", "center_crosswalk", "right_sidewalk"),
        ped_count,
    )
    pedestrians = [
        PedestrianSpec(
            location=loc,
            crossing=loc != "right_sidewalk",
            visible=rng.choice((True, True, True, False)),
        )
        for loc in ped_locations
    ]

    signal = TrafficSignalSpec(
        state=rng.choice(("red", "yellow", "green")),
        position=rng.choice(("left", "right")),
        visible=rng.choice((True, True, True, False)),
    )

    sign_count = 1 + (seed + scene_index) % 2
    sign_positions = rng.sample(("left", "right"), sign_count)
    road_signs = [
        RoadSignSpec(
            sign_type=rng.choice(tuple(SIGN_LABELS.keys())),
            position=pos,
            visible=rng.choice((True, True, True, False)),
        )
        for pos in sign_positions
    ]

    lane_markings = LaneMarkingSpec(
        style=rng.choice(tuple(MARKING_LABELS.keys())),
        visible=True,
    )

    hazard_count = (seed + scene_index + 1) % 3
    hazard_lanes = rng.sample(LANE_ORDER, hazard_count)
    road_hazards = [
        RoadHazardSpec(
            hazard_type=rng.choice(tuple(ROAD_HAZARD_LABELS.keys())),
            lane=lane,
            visible=rng.choice((True, True, True, False)),
        )
        for lane in hazard_lanes
    ]

    return RoadTrafficSceneSpec(
        vehicles=vehicles,
        pedestrians=pedestrians,
        traffic_signal=signal,
        road_signs=road_signs,
        lane_markings=lane_markings,
        road_hazards=road_hazards,
    )


def _road_traffic_batch_id(request: RoadTrafficGenerationRequest) -> str:
    if request.scene_specs is None:
        variation_data = "seeded_road_traffic_variations"
    else:
        variation_data = json.dumps(
            [scene.model_dump(mode="json") for scene in request.scene_specs],
            sort_keys=True,
            separators=(",", ":"),
        )
    fingerprint = hashlib.sha256(variation_data.encode("utf-8")).hexdigest()[:12]
    return (
        f"v{ROAD_TRAFFIC_GENERATOR_VERSION}-seed-{request.seed}-count-{request.count}-{fingerprint}"
    )


def _questions_for_road_traffic_scene(
    vehicles: list[SyntheticVehicle],
    pedestrians: list[SyntheticPedestrian],
    traffic_signal: SyntheticTrafficSignal | None,
    road_signs: list[SyntheticRoadSign],
    lane_markings: SyntheticLaneMarking,
    road_hazards: list[SyntheticRoadHazard],
    scene_id: str,
    image_filename: str,
    image_sha256: str,
    seed: int,
) -> list[SyntheticQuestion]:
    visible_vehicles = [v for v in vehicles if v.visible]
    visible_pedestrians = [p for p in pedestrians if p.visible]
    visible_signs = [s for s in road_signs if s.visible]
    visible_hazards = [h for h in road_hazards if h.visible]

    vehicle_evidence = [
        EvidenceObjectVisibility(
            object_id=v.object_id,
            object_type=v.vehicle_type,
            present=True,
            visible=v.visible,
        )
        for v in vehicles
    ]
    pedestrian_evidence = [
        EvidenceObjectVisibility(
            object_id=p.object_id,
            object_type="pedestrian",
            present=True,
            visible=p.visible,
        )
        for p in pedestrians
    ]
    signal_evidence = (
        [
            EvidenceObjectVisibility(
                object_id=traffic_signal.object_id,
                object_type="traffic_signal",
                present=True,
                visible=traffic_signal.visible,
            )
        ]
        if traffic_signal is not None
        else []
    )
    sign_evidence = [
        EvidenceObjectVisibility(
            object_id=s.object_id,
            object_type=s.sign_type,
            present=True,
            visible=s.visible,
        )
        for s in road_signs
    ]
    marking_evidence = [
        EvidenceObjectVisibility(
            object_id=lane_markings.object_id,
            object_type=lane_markings.style,
            present=True,
            visible=lane_markings.visible,
        )
    ]
    hazard_evidence = [
        EvidenceObjectVisibility(
            object_id=h.object_id,
            object_type=h.hazard_type,
            present=True,
            visible=h.visible,
        )
        for h in road_hazards
    ]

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

    add_question(
        "vehicles",
        "How many vehicles are visible?",
        str(len(visible_vehicles)),
        vehicle_evidence,
    )
    add_question(
        "pedestrians",
        "How many pedestrians are visible?",
        str(len(visible_pedestrians)),
        pedestrian_evidence,
    )
    add_question(
        "traffic_signals",
        "What color is the visible traffic signal?",
        traffic_signal.state if (traffic_signal and traffic_signal.visible) else "none",
        signal_evidence,
    )
    add_question(
        "road_signs",
        "Which road signs are visible?",
        (
            ", ".join(
                sorted(SIGN_LABELS[s.sign_type] for s in visible_signs)
            )
            if visible_signs
            else "none"
        ),
        sign_evidence,
    )
    add_question(
        "lane_markings",
        "What type of lane marking is visible?",
        MARKING_LABELS[lane_markings.style] if lane_markings.visible else "none",
        marking_evidence,
    )
    add_question(
        "road_hazards",
        "How many road hazards are visible?",
        str(len(visible_hazards)),
        hazard_evidence,
    )
    for hazard in visible_hazards:
        add_question(
            "road_hazards",
            f"Which road hazard is visible in the {LANE_LABELS[hazard.lane]}?",
            ROAD_HAZARD_LABELS[hazard.hazard_type],
            [item for item in hazard_evidence if item.object_id == hazard.object_id],
        )
    return questions


def _draw_lane_markings(
    draw: ImageDraw.ImageDraw,
    marking: SyntheticLaneMarking,
) -> None:
    if not marking.visible:
        return
    if marking.style == "solid_white":
        for x in (340, 620):
            draw.line((x, 290, x, IMAGE_HEIGHT), fill="#eef2f6", width=6)
    elif marking.style == "dashed_yellow":
        for x in (340, 620):
            for y in range(300, IMAGE_HEIGHT, 64):
                draw.line((x, y, x, min(y + 34, IMAGE_HEIGHT)), fill="#f3c630", width=6)
    elif marking.style == "double_yellow":
        for x in (474, 486):
            draw.line((x, 290, x, IMAGE_HEIGHT), fill="#f3c630", width=5)
    else:
        for x in range(130, 830, 58):
            draw.rectangle((x, 530, x + 32, 578), fill="#eef2f6")


def _draw_traffic_signal(
    draw: ImageDraw.ImageDraw,
    signal: SyntheticTrafficSignal | None,
    font: ImageFont.ImageFont,
) -> None:
    if signal is None or not signal.visible:
        return
    x = 120 if signal.position == "left" else 840
    draw.rectangle((x - 5, 165, x + 5, 310), fill="#2a323b")
    draw.rounded_rectangle((x - 24, 78, x + 24, 178), radius=8, fill="#1f252c", outline="#4e5964", width=3)
    colors = {
        "red": ("#f03e3e" if signal.state == "red" else "#442222", 98),
        "yellow": ("#f5c527" if signal.state == "yellow" else "#443c1e", 128),
        "green": ("#38d97c" if signal.state == "green" else "#1f422d", 158),
    }
    for _, (fill, cy) in colors.items():
        draw.ellipse((x - 11, cy - 11, x + 11, cy + 11), fill=fill)
    draw.text((x - 18, 184), signal.state.upper(), fill="#f4f6f8", font=font)


def _draw_road_sign(
    draw: ImageDraw.ImageDraw,
    sign: SyntheticRoadSign,
    font: ImageFont.ImageFont,
) -> None:
    if not sign.visible:
        return
    x = 65 if sign.position == "left" else 895
    draw.rectangle((x - 4, 240, x + 4, 330), fill="#5c6670")
    if sign.sign_type == "stop_sign":
        draw.regular_polygon((x, 212, 28), n_sides=8, fill="#d42b2b", outline="#ffffff")
        draw.text((x - 13, 206), "STOP", fill="#ffffff", font=font)
    elif sign.sign_type == "speed_limit_40":
        draw.rectangle((x - 24, 184, x + 24, 238), fill="#f5f7fa", outline="#20262c", width=3)
        draw.text((x - 15, 198), "40", fill="#181c20", font=font)
    elif sign.sign_type == "pedestrian_crossing":
        draw.polygon([(x, 180), (x - 26, 234), (x + 26, 234)], fill="#f2c42a", outline="#1d2228")
        draw.text((x - 10, 212), "PED", fill="#1d2228", font=font)
    else:
        draw.ellipse((x - 25, 185, x + 25, 235), fill="#d42b2b", outline="#ffffff", width=3)
        draw.rectangle((x - 16, 206, x + 16, 214), fill="#ffffff")


def _draw_vehicle(
    draw: ImageDraw.ImageDraw,
    vehicle: SyntheticVehicle,
    font: ImageFont.ImageFont,
) -> None:
    if not vehicle.visible:
        return
    x = {"left_lane": 225, "center_lane": 480, "right_lane": 735}[vehicle.lane]
    body_color = VEHICLE_HEX[vehicle.color]
    if vehicle.vehicle_type == "bus":
        draw.rounded_rectangle((x - 58, 325, x + 58, 445), radius=10, fill=body_color, outline="#1c232b", width=3)
        draw.rectangle((x - 46, 342, x + 46, 385), fill="#9ec6de")
    elif vehicle.vehicle_type == "truck":
        draw.rounded_rectangle((x - 62, 340, x + 25, 442), radius=6, fill=body_color, outline="#1c232b", width=3)
        draw.rounded_rectangle((x + 22, 368, x + 62, 442), radius=6, fill="#d5dce4", outline="#1c232b", width=3)
    elif vehicle.vehicle_type == "motorcycle":
        draw.rounded_rectangle((x - 26, 392, x + 26, 434), radius=8, fill=body_color, outline="#1c232b", width=3)
    else:
        draw.rounded_rectangle((x - 48, 378, x + 48, 442), radius=10, fill=body_color, outline="#1c232b", width=3)
        draw.polygon([(x - 30, 378), (x - 16, 350), (x + 18, 350), (x + 32, 378)], fill="#9ec6de", outline="#1c232b")
    draw.ellipse((x - 36, 430, x - 14, 452), fill="#171b20")
    draw.ellipse((x + 14, 430, x + 36, 452), fill="#171b20")
    draw.text((x - 24, 456), vehicle.vehicle_type.upper(), fill="#f4f6f8", font=font)


def _draw_pedestrian(
    draw: ImageDraw.ImageDraw,
    ped: SyntheticPedestrian,
) -> None:
    if not ped.visible:
        return
    x = {"left_crosswalk": 280, "center_crosswalk": 480, "right_sidewalk": 860}[ped.location]
    y = 505 if ped.location != "right_sidewalk" else 420
    draw.ellipse((x - 10, y - 42, x + 10, y - 22), fill="#e3b68e", outline="#2a2420")
    draw.rounded_rectangle((x - 12, y - 20, x + 12, y + 18), radius=4, fill="#49a6e8", outline="#1b2630", width=2)
    draw.line((x - 6, y + 18, x - 10, y + 48), fill="#26313c", width=6)
    draw.line((x + 6, y + 18, x + 10, y + 48), fill="#26313c", width=6)


def _draw_road_hazard(
    draw: ImageDraw.ImageDraw,
    hazard: SyntheticRoadHazard,
    font: ImageFont.ImageFont,
) -> None:
    if not hazard.visible:
        return
    x = {"left_lane": 225, "center_lane": 480, "right_lane": 735}[hazard.lane]
    y = 606
    if hazard.hazard_type == "pothole":
        draw.ellipse((x - 38, y - 16, x + 38, y + 18), fill="#1a1d21", outline="#5a6066", width=3)
    elif hazard.hazard_type == "construction_cone":
        draw.polygon([(x, y - 34), (x - 20, y + 16), (x + 20, y + 16)], fill="#f26b21", outline="#281a12")
        draw.rectangle((x - 11, y - 10, x + 11, y - 2), fill="#ffffff")
    elif hazard.hazard_type == "fallen_debris":
        draw.rectangle((x - 32, y - 14, x + 6, y + 14), fill="#8e6c4e", outline="#2b2118", width=2)
        draw.rectangle((x + 2, y - 8, x + 34, y + 16), fill="#73553b", outline="#2b2118", width=2)
    else:
        draw.ellipse((x - 42, y - 14, x + 42, y + 16), fill="#3a7aa8", outline="#80b8df", width=2)
    draw.text((x - 42, y + 24), ROAD_HAZARD_LABELS[hazard.hazard_type].upper(), fill="#f8f5e6", font=font)


def _render_road_traffic_scene(
    vehicles: list[SyntheticVehicle],
    pedestrians: list[SyntheticPedestrian],
    traffic_signal: SyntheticTrafficSignal | None,
    road_signs: list[SyntheticRoadSign],
    lane_markings: SyntheticLaneMarking,
    road_hazards: list[SyntheticRoadHazard],
) -> bytes:
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "#9ec0db")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    draw.rectangle((0, 0, IMAGE_WIDTH, 54), fill="#1b2a38")
    draw.text((24, 20), "ROAD TRAFFIC & DRIVING SAFETY", fill="#ffffff", font=font)

    # Sky & horizon buildings
    draw.rectangle((0, 55, IMAGE_WIDTH, 290), fill="#9ec0db")
    for bx, bw, bh in ((40, 110, 130), (190, 140, 160), (410, 130, 140), (620, 150, 175), (810, 110, 125)):
        draw.rectangle((bx, 290 - bh, bx + bw, 290), fill="#6c7f91", outline="#4f5f6e", width=2)

    # Sidewalks & Asphalt Road
    draw.rectangle((0, 290, IMAGE_WIDTH, IMAGE_HEIGHT), fill="#3d434a")
    draw.rectangle((0, 290, 95, IMAGE_HEIGHT), fill="#878e96")
    draw.rectangle((IMAGE_WIDTH - 95, 290, IMAGE_WIDTH, IMAGE_HEIGHT), fill="#878e96")

    _draw_lane_markings(draw, lane_markings)
    _draw_traffic_signal(draw, traffic_signal, font)
    for sign in road_signs:
        _draw_road_sign(draw, sign, font)
    for hazard in road_hazards:
        _draw_road_hazard(draw, hazard, font)
    for vehicle in vehicles:
        _draw_vehicle(draw, vehicle, font)
    for ped in pedestrians:
        _draw_pedestrian(draw, ped)

    output = BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def generate_road_traffic_dataset(
    request: RoadTrafficGenerationRequest,
    output_directory: Path,
) -> RoadTrafficBatchResponse:
    batch_id = _road_traffic_batch_id(request)
    batch_directory = output_directory / batch_id
    batch_directory.mkdir(parents=True, exist_ok=True)
    scene_results = []
    family = IMAGE_FAMILY_REGISTRY["road_traffic_safety"]

    for scene_index in range(request.count):
        spec = (
            request.scene_specs[scene_index]
            if request.scene_specs is not None
            else _default_road_traffic_spec(request.seed, scene_index)
        )
        scene_id = f"scene-{scene_index:04d}"
        vehicles = [
            SyntheticVehicle(object_id=f"vehicle-{idx:02d}", **v.model_dump())
            for idx, v in enumerate(spec.vehicles, start=1)
        ]
        pedestrians = [
            SyntheticPedestrian(object_id=f"pedestrian-{idx:02d}", **p.model_dump())
            for idx, p in enumerate(spec.pedestrians, start=1)
        ]
        signal = (
            SyntheticTrafficSignal(object_id="signal-01", **spec.traffic_signal.model_dump())
            if spec.traffic_signal is not None
            else None
        )
        signs = [
            SyntheticRoadSign(object_id=f"sign-{idx:02d}", **s.model_dump())
            for idx, s in enumerate(spec.road_signs, start=1)
        ]
        markings = SyntheticLaneMarking(
            object_id="lane-marking-01",
            **spec.lane_markings.model_dump(),
        )
        hazards = [
            SyntheticRoadHazard(object_id=f"hazard-{idx:02d}", **h.model_dump())
            for idx, h in enumerate(spec.road_hazards, start=1)
        ]

        image_bytes = _render_road_traffic_scene(
            vehicles,
            pedestrians,
            signal,
            signs,
            markings,
            hazards,
        )
        image_filename = f"{scene_id}.png"
        image_sha256 = hashlib.sha256(image_bytes).hexdigest()
        metadata = RoadTrafficSceneMetadata(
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
            vehicles=vehicles,
            pedestrians=pedestrians,
            traffic_signal=signal,
            road_signs=signs,
            lane_markings=markings,
            road_hazards=hazards,
            questions=_questions_for_road_traffic_scene(
                vehicles,
                pedestrians,
                signal,
                signs,
                markings,
                hazards,
                scene_id,
                image_filename,
                image_sha256,
                request.seed,
            ),
        )
        metadata_bytes = (
            json.dumps(metadata.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n"
        ).encode("utf-8")
        metadata_path, image_path = _safe_scene_paths(
            output_directory,
            batch_id,
            scene_id,
        )
        if is_supabase_enabled():
            existing_scene = sb_read_synthetic_scene(
                "road_traffic_safety", batch_id, scene_id
            )
            if existing_scene is not None:
                if existing_scene.get("image_sha256") != metadata.image_sha256:
                    raise FileExistsError(
                        f"Existing synthetic output differs from requested scene: {image_filename}"
                    )
            else:
                sb_save_synthetic_scene(
                    "road_traffic_safety",
                    metadata.model_dump(mode="json"),
                    image_bytes,
                    ROAD_TRAFFIC_GENERATOR_VERSION,
                )
        else:
            for path, contents in ((metadata_path, metadata_bytes), (image_path, image_bytes)):
                if path.exists() and path.read_bytes() != contents:
                    raise FileExistsError(
                        f"Existing synthetic output differs from requested scene: {path.name}"
                    )
            _write_once(metadata_path, metadata_bytes)
            _write_once(image_path, image_bytes)

        route_base = f"/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}"
        scene_results.append(
            RoadTrafficSceneResult(
                metadata=metadata,
                metadata_url=route_base,
                image_url=f"{route_base}/image",
            )
        )

    return RoadTrafficBatchResponse(
        batch_id=batch_id,
        seed=request.seed,
        count=request.count,
        scenes=scene_results,
    )


def load_road_traffic_scene(
    output_directory: Path,
    batch_id: str,
    scene_id: str,
) -> RoadTrafficSceneMetadata:
    metadata_path, _ = _safe_scene_paths(output_directory, batch_id, scene_id)
    if is_supabase_enabled():
        raw = sb_read_synthetic_scene("road_traffic_safety", batch_id, scene_id)
        if raw is None:
            raise FileNotFoundError(f"Synthetic scene not found: {batch_id}/{scene_id}")
        return RoadTrafficSceneMetadata.model_validate(raw)
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    return RoadTrafficSceneMetadata.model_validate(raw)


def save_road_traffic_scene_metadata(
    output_directory: Path,
    metadata: RoadTrafficSceneMetadata,
) -> None:
    if is_supabase_enabled():
        _safe_scene_paths(output_directory, metadata.batch_id, metadata.scene_id)
        sb_save_synthetic_scene_metadata(
            "road_traffic_safety",
            metadata.model_dump(mode="json"),
        )
        return
    metadata_path, _ = _safe_scene_paths(
        output_directory,
        metadata.batch_id,
        metadata.scene_id,
    )
    serialized = (
        json.dumps(metadata.model_dump(mode="json"), ensure_ascii=False, indent=2)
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


def list_road_traffic_scenes(output_directory: Path) -> list[RoadTrafficSceneMetadata]:
    if is_supabase_enabled():
        return [
            RoadTrafficSceneMetadata.model_validate(item)
            for item in sb_list_synthetic_scenes("road_traffic_safety")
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
                load_road_traffic_scene(
                    output_directory,
                    batch_directory.name,
                    scene_id,
                )
            )
    return scenes


def list_road_traffic_scene_summaries(
    output_directory: Path,
) -> list[SyntheticSceneSummary]:
    summaries = []
    for metadata in list_road_traffic_scenes(output_directory):
        statuses = [q.review_status for q in metadata.questions]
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


def list_approved_road_traffic_references(
    output_directory: Path,
) -> list[SyntheticApprovedReference]:
    references = []
    for metadata in list_road_traffic_scenes(output_directory):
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
                        "/synthetic-datasets/road-traffic-safety/"
                        f"{metadata.batch_id}/{metadata.scene_id}/image"
                    ),
                    question=question,
                )
            )
    return references


def list_road_traffic_review_history(
    output_directory: Path,
) -> list[SyntheticReviewHistoryItem]:
    history = []
    for metadata in list_road_traffic_scenes(output_directory):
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
