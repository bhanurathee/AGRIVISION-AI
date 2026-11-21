"""
AgriVision AI - Database Models & Schemas
==========================================
Data models and schemas for prediction history and agronomic feedback tracking.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any


@dataclass
class PredictionRecord:
    """Represents a persisted crop disease prediction record."""
    id: Optional[int] = None
    prediction_uuid: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    crop_name: str = ""
    predicted_class: str = ""
    display_name: str = ""
    confidence_score: float = 0.0
    severity_percentage: Optional[float] = None
    severity_category: Optional[str] = None
    model_name: str = ""
    image_filename: str = ""
    gradcam_filename: Optional[str] = None
    top3_json: Optional[str] = None
    calibration_method: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "prediction_uuid": self.prediction_uuid,
            "timestamp": self.timestamp,
            "crop_name": self.crop_name,
            "predicted_class": self.predicted_class,
            "display_name": self.display_name,
            "confidence_score": self.confidence_score,
            "severity_percentage": self.severity_percentage,
            "severity_category": self.severity_category,
            "model_name": self.model_name,
            "image_filename": self.image_filename,
            "gradcam_filename": self.gradcam_filename,
            "top3_json": self.top3_json,
            "calibration_method": self.calibration_method
        }


@dataclass
class FeedbackRecord:
    """Represents farmer or agronomic expert feedback for a prediction."""
    id: Optional[int] = None
    prediction_id: int = 0
    rating: str = "Not sure"  # 'Correct', 'Incorrect', 'Not sure'
    farmer_notes: Optional[str] = None
    expert_verified_disease: Optional[str] = None
    expert_notes: Optional[str] = None
    is_expert_verified: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "prediction_id": self.prediction_id,
            "rating": self.rating,
            "farmer_notes": self.farmer_notes,
            "expert_verified_disease": self.expert_verified_disease,
            "expert_notes": self.expert_notes,
            "is_expert_verified": self.is_expert_verified,
            "timestamp": self.timestamp
        }

