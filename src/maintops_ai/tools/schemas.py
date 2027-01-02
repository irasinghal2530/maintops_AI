"""Argument models: everything the LLM passes to a tool is checked here before anything runs."""

from typing import Literal

from pydantic import BaseModel, Field

from maintops_ai.config import SIM_DAYS
from maintops_ai.equipment.database import SIGNALS

MOTOR_ID_PATTERN = r"^M-\d{3}$"

Signal = Literal["load_pct", "current_a", "speed_rpm", "winding_temp_c", "bearing_temp_c", "vibration_mm_s"]
MotorId = Field(pattern=MOTOR_ID_PATTERN, description="Motor ID, e.g. 'M-104'")


class GetEquipment(BaseModel):
    motor_id: str = MotorId


class GetSensorHistory(BaseModel):
    motor_id: str = MotorId
    signals: list[Signal] = Field(default_factory=lambda: list(SIGNALS), description="Signals to return; default all")
    days: int = Field(7, ge=1, le=SIM_DAYS, description=f"How many days back from now (1-{SIM_DAYS})")


class AnalyzeSensorTrends(BaseModel):
    motor_id: str = MotorId
    signals: list[Signal] = Field(default_factory=lambda: list(SIGNALS), description="Signals to analyze; default all")
    days: int = Field(7, ge=1, le=SIM_DAYS, description=f"Window to summarize, days back from now (1-{SIM_DAYS})")


class FindSimilarIncidents(BaseModel):
    symptoms: str = Field(min_length=3, max_length=300, description="Observed symptoms in plain words")
    motor_id: str | None = Field(None, pattern=MOTOR_ID_PATTERN, description="Optional: rank incidents on the same model first")
    limit: int = Field(3, ge=1, le=5)


class DraftWorkOrder(BaseModel):
    motor_id: str = MotorId
    title: str = Field(min_length=5, max_length=120)
    priority: Literal["low", "medium", "high", "urgent"]
    problem: str = Field(min_length=10, max_length=1000, description="What was observed, with measured values")
    actions: list[str] = Field(min_length=1, max_length=10, description="Proposed inspection or repair steps")
    evidence: list[str] = Field(min_length=1, max_length=10, description="Sources: data findings and manual citations")
