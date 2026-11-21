"""
AgriVision AI - SQLite Database Repository
===========================================
Production-ready SQLite persistence for:
1. Crop leaf disease predictions (Image, model used, class, confidence, severity)
2. Farmer feedback & agronomic expert verification
3. Aggregate statistics for the analytical dashboard

Features:
- Thread-safe connection handling
- Foreign key cascade deletions
- Image artifact path tracking
- Error logging and graceful recovery
"""

import os
import json
import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

from database.models import PredictionRecord, FeedbackRecord

logger = logging.getLogger(__name__)

# Resolve project data paths from this file so the app also works after cloning
# to a different machine or launching it from another working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DB_DIR / "agrivision.db"
DEFAULT_UPLOADS_DIR = DEFAULT_DB_DIR / "uploads"


class DatabaseManager:
    """Manages SQLite operations for AgriVision AI."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, uploads_dir: Path = DEFAULT_UPLOADS_DIR):
        self.db_path = Path(db_path)
        self.uploads_dir = Path(uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        """Initializes database tables and performance indexes."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # Table: Predictions
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        prediction_uuid TEXT UNIQUE NOT NULL,
                        timestamp DATETIME NOT NULL,
                        crop_name TEXT NOT NULL,
                        predicted_class TEXT NOT NULL,
                        display_name TEXT NOT NULL,
                        confidence_score REAL NOT NULL,
                        severity_percentage REAL,
                        severity_category TEXT,
                        model_name TEXT NOT NULL,
                        image_filename TEXT NOT NULL,
                        gradcam_filename TEXT,
                        top3_json TEXT,
                        calibration_method TEXT
                    );
                """)

                # Table: Farmer Feedback
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        prediction_id INTEGER NOT NULL,
                        rating TEXT NOT NULL,
                        farmer_notes TEXT,
                        expert_verified_disease TEXT,
                        expert_notes TEXT,
                        is_expert_verified INTEGER DEFAULT 0,
                        timestamp DATETIME NOT NULL,
                        FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
                    );
                """)

                # Indexes
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_crop ON predictions(crop_name);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_timestamp ON predictions(timestamp);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_class ON predictions(predicted_class);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_pred_id ON feedback(prediction_id);")

                prediction_columns = {row[1] for row in cursor.execute("PRAGMA table_info(predictions)").fetchall()}
                if "calibration_method" not in prediction_columns:
                    cursor.execute("ALTER TABLE predictions ADD COLUMN calibration_method TEXT;")

                conn.commit()
                logger.info(f"Database schema initialized successfully at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize database schema: {e}")
            raise

    # ------------------ PREDICTIONS CRUD ------------------

    def insert_prediction(self, record: PredictionRecord) -> Tuple[bool, Optional[int], Optional[str]]:
        """
        Inserts a new prediction record into SQLite.
        Returns: (success: bool, record_id: Optional[int], error_message: Optional[str])
        """
        query = """
            INSERT INTO predictions (
                prediction_uuid, timestamp, crop_name, predicted_class, display_name,
                confidence_score, severity_percentage, severity_category, model_name,
                image_filename, gradcam_filename, top3_json, calibration_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (
                    record.prediction_uuid,
                    record.timestamp,
                    record.crop_name,
                    record.predicted_class,
                    record.display_name,
                    float(record.confidence_score),
                    float(record.severity_percentage) if record.severity_percentage is not None else None,
                    record.severity_category,
                    record.model_name,
                    record.image_filename,
                    record.gradcam_filename,
                    record.top3_json,
                    record.calibration_method
                ))
                conn.commit()
                record_id = cursor.lastrowid
                return True, record_id, None
        except sqlite3.Error as e:
            logger.error(f"SQLite insert prediction error: {e}")
            return False, None, f"Database error inserting prediction: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error inserting prediction: {e}")
            return False, None, f"Error saving prediction record: {str(e)}"

    def get_prediction(self, prediction_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves a single prediction record by ID, including any existing feedback."""
        query = """
            SELECT p.*, f.id AS feedback_id, f.rating, f.farmer_notes,
                   f.expert_verified_disease, f.expert_notes, f.is_expert_verified,
                   f.timestamp AS feedback_timestamp
            FROM predictions p
            LEFT JOIN feedback f ON p.id = f.prediction_id
            WHERE p.id = ?;
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (prediction_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                return dict(row)
        except Exception as e:
            logger.error(f"Error fetching prediction {prediction_id}: {e}")
            return None

    def get_all_predictions(self, crop_filter: Optional[str] = None, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Retrieves list of prediction records with optional crop filtering."""
        params: List[Any] = []
        where_clause = ""
        if crop_filter and crop_filter.lower() != "all":
            where_clause = "WHERE LOWER(p.crop_name) = LOWER(?)"
            params.append(crop_filter)

        query = f"""
            SELECT p.*, f.rating AS feedback_rating
            FROM predictions p
            LEFT JOIN feedback f ON p.id = f.prediction_id
            {where_clause}
            ORDER BY p.timestamp DESC
            LIMIT ? OFFSET ?;
        """
        params.extend([limit, offset])

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, params)
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error fetching predictions list: {e}")
            return []

    def delete_prediction(self, prediction_id: int) -> Tuple[bool, Optional[str]]:
        """
        Deletes a prediction and its cascade feedback from SQLite, and deletes associated images from disk.
        """
        try:
            record = self.get_prediction(prediction_id)
            if not record:
                return False, f"Prediction ID {prediction_id} does not exist."

            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM predictions WHERE id = ?;", (prediction_id,))
                conn.commit()

            # Attempt to delete stored image files if located in uploads dir
            for fn in [record.get("image_filename"), record.get("gradcam_filename")]:
                if fn:
                    p = Path(fn)
                    if p.exists() and str(self.uploads_dir) in str(p.resolve()):
                        try:
                            p.unlink(missing_ok=True)
                        except Exception as img_err:
                            logger.warning(f"Failed to delete image file {p}: {img_err}")

            return True, None
        except Exception as e:
            logger.error(f"Error deleting prediction {prediction_id}: {e}")
            return False, f"Failed to delete record: {str(e)}"

    # ------------------ FEEDBACK CRUD ------------------

    def save_feedback(self, feedback: FeedbackRecord) -> Tuple[bool, Optional[str]]:
        """
        Saves or updates user/expert feedback for a prediction.
        """
        check_query = "SELECT id FROM feedback WHERE prediction_id = ?;"
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(check_query, (feedback.prediction_id,))
                existing = cursor.fetchone()

                if existing:
                    update_query = """
                        UPDATE feedback
                        SET rating = ?, farmer_notes = ?, expert_verified_disease = ?,
                            expert_notes = ?, is_expert_verified = ?, timestamp = ?
                        WHERE id = ?;
                    """
                    cursor.execute(update_query, (
                        feedback.rating,
                        feedback.farmer_notes,
                        feedback.expert_verified_disease,
                        feedback.expert_notes,
                        1 if feedback.is_expert_verified else 0,
                        feedback.timestamp,
                        existing["id"]
                    ))
                else:
                    insert_query = """
                        INSERT INTO feedback (
                            prediction_id, rating, farmer_notes, expert_verified_disease,
                            expert_notes, is_expert_verified, timestamp
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """
                    cursor.execute(insert_query, (
                        feedback.prediction_id,
                        feedback.rating,
                        feedback.farmer_notes,
                        feedback.expert_verified_disease,
                        feedback.expert_notes,
                        1 if feedback.is_expert_verified else 0,
                        feedback.timestamp
                    ))
                conn.commit()
                return True, None
        except Exception as e:
            logger.error(f"Error saving feedback for prediction {feedback.prediction_id}: {e}")
            return False, f"Failed to record feedback: {str(e)}"

    # ------------------ DASHBOARD METRICS ------------------

    def get_dashboard_statistics(self) -> Dict[str, Any]:
        """
        Computes aggregate metrics from actual SQLite database records.
        Returns:
            - total_predictions
            - healthy_count
            - diseased_count
            - average_confidence
            - crop_distribution: Dict[crop, count]
            - top_diseases: List[Dict[str, Any]] (disease_name, count)
            - feedback_distribution: Dict[str, int]
            - model_usage_distribution: Dict[str, int]
        """
        stats: Dict[str, Any] = {
            "total_predictions": 0,
            "healthy_count": 0,
            "diseased_count": 0,
            "average_confidence": 0.0,
            "crop_distribution": {},
            "top_diseases": [],
            "feedback_distribution": {"Correct": 0, "Incorrect": 0, "Not sure": 0},
            "model_usage_distribution": {}
        }

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # Total count & average confidence
                cursor.execute("SELECT COUNT(*), AVG(confidence_score) FROM predictions;")
                total, avg_conf = cursor.fetchone()
                stats["total_predictions"] = total or 0
                stats["average_confidence"] = round((avg_conf or 0.0) * 100, 2)

                # Healthy vs Diseased
                cursor.execute("""
                    SELECT 
                        SUM(CASE WHEN LOWER(predicted_class) LIKE '%healthy%' THEN 1 ELSE 0 END),
                        SUM(CASE WHEN LOWER(predicted_class) NOT LIKE '%healthy%' THEN 1 ELSE 0 END)
                    FROM predictions;
                """)
                h_count, d_count = cursor.fetchone()
                stats["healthy_count"] = h_count or 0
                stats["diseased_count"] = d_count or 0

                # Crop distribution
                cursor.execute("SELECT crop_name, COUNT(*) FROM predictions GROUP BY crop_name ORDER BY COUNT(*) DESC;")
                stats["crop_distribution"] = {row[0]: row[1] for row in cursor.fetchall()}

                # Top diseases (excluding healthy)
                cursor.execute("""
                    SELECT display_name, COUNT(*) as c
                    FROM predictions
                    WHERE LOWER(predicted_class) NOT LIKE '%healthy%'
                    GROUP BY display_name
                    ORDER BY c DESC
                    LIMIT 8;
                """)
                stats["top_diseases"] = [{"disease": row[0], "count": row[1]} for row in cursor.fetchall()]

                # Feedback stats
                cursor.execute("SELECT rating, COUNT(*) FROM feedback GROUP BY rating;")
                for r, c in cursor.fetchall():
                    if r in stats["feedback_distribution"]:
                        stats["feedback_distribution"][r] = c
                    else:
                        stats["feedback_distribution"][r] = c

                # Model usage distribution
                cursor.execute("SELECT model_name, COUNT(*) FROM predictions GROUP BY model_name;")
                stats["model_usage_distribution"] = {row[0]: row[1] for row in cursor.fetchall()}

        except Exception as e:
            logger.error(f"Error computing dashboard statistics: {e}")

        return stats


# Global Singleton
_GLOBAL_DB_MANAGER = None


def get_db_manager() -> DatabaseManager:
    """Returns singleton DatabaseManager instance."""
    global _GLOBAL_DB_MANAGER
    if _GLOBAL_DB_MANAGER is None:
        _GLOBAL_DB_MANAGER = DatabaseManager()
    return _GLOBAL_DB_MANAGER

