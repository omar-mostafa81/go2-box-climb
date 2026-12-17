"""Success models for the value-based sequencer (Isaac-free): P(jump succeeds | box and robot at its start).

One model per jump skill, fitted on the wide-start jump evaluations (scripts/sequencer/collect_jump_data.py).
The inputs are the start in the box's own frame, so the same function serves the logged rows and the live
state: box gap to the platform, box sideways offset and yaw, and the robot's distance behind the box's back
face, sideways offset from the box's center line and heading, both relative to the box. A logistic
regression on these inputs and their squares and products (degree 2) can learn "too close" and "too far",
which a linear model cannot.
"""

import pickle

import numpy as np

from go2_box_climb.common import constants as C

# The box placements the jump data covers (collect_jump_data.py): outside them the models extrapolate.
BOX_DATA_RANGE = {"box_gap": (0.0, 0.18), "box_offset_y": (-0.15, 0.15), "box_yaw": (-np.deg2rad(15.0), np.deg2rad(15.0))}
FEATURES = ("box_gap", "box_offset_y", "box_yaw", "robot_back", "robot_side", "robot_heading")


def start_features(box_gap, box_offset_y, box_yaw, robot_x, robot_y, robot_yaw) -> np.ndarray:
    """The model inputs (FEATURES) from a trial-log row's start columns (numbers or equal-length arrays)."""
    box_gap, box_offset_y, box_yaw, robot_x, robot_y, robot_yaw = map(
        np.asarray, (box_gap, box_offset_y, box_yaw, robot_x, robot_y, robot_yaw))
    half = C.BOX_SIZE[0] / 2 * np.abs(np.cos(box_yaw)) + C.BOX_SIZE[1] / 2 * np.abs(np.sin(box_yaw))
    box_x = C.PLATFORM_FRONT_X - box_gap - half
    box_y = C.BOX_TARGET_POS[1] + box_offset_y
    dx, dy = robot_x - box_x, robot_y - box_y
    c, s = np.cos(box_yaw), np.sin(box_yaw)
    along, side = c * dx + s * dy, -s * dx + c * dy  # robot in the box frame (x toward the platform)
    heading = (robot_yaw - box_yaw + np.pi) % (2 * np.pi) - np.pi
    return np.stack([box_gap, box_offset_y, box_yaw, -along - C.BOX_SIZE[0] / 2, side, heading], axis=-1)


def row_features(row: dict) -> np.ndarray:
    return start_features(*(float(row[k]) for k in ("box_gap", "box_offset_y", "box_yaw", "robot_x", "robot_y", "robot_yaw")))


def fit(X: np.ndarray, y: np.ndarray):
    """A calibrated P(success) model: scaled inputs -> degree-2 terms -> logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return make_pipeline(StandardScaler(), PolynomialFeatures(2), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)


class ValueModel:
    """P(success) per jump skill, and mean duration and success rate per skill (full-task logs): what the
    value-based sequencer scores its choices with."""

    def __init__(self, models: dict, durations: dict[str, float], rates: dict[str, float] | None = None):
        self.models, self.durations, self.rates = models, durations, rates or {}

    def p_success(self, skill: str, features: np.ndarray) -> np.ndarray:
        return self.models[skill].predict_proba(np.atleast_2d(features))[:, 1]

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "durations": self.durations, "rates": self.rates}, f)

    @classmethod
    def load(cls, path) -> "ValueModel":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["models"], d["durations"], d.get("rates"))
