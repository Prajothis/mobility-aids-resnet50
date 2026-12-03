"""Reusable temporal prediction visualization, independent of model/explainability code."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import time
import pandas as pd

REQUIRED_COLUMNS = {"image_path", "true_label", "predicted_label", "probability_class_1"}


def _default_timestamp_extractor(image_path: Union[str, Path]) -> float:
    """Extract timestamps from filenames such as seq_1468843519.7.png."""
    stem = Path(str(image_path)).stem
    try:
        return float(stem.removeprefix("seq_"))
    except ValueError as exc:
        raise ValueError(
            f"Cannot extract timestamp from {image_path!r}. Provide a timestamp "
            "column or a timestamp_extractor function."
        ) from exc


def prepare_temporal_data(
    results_df: pd.DataFrame,
    gap_threshold_seconds: float = 60,
    timestamp_col: Optional[str] = None,
    timestamp_extractor: Optional[Callable[[str], float]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare prediction results and calculate provisional temporal sequences.

    ``results_df`` must contain image_path, true_label, predicted_label and
    probability_class_1. Timestamps can be supplied in ``timestamp_col`` (or an
    existing ``timestamp`` column); otherwise they are extracted from filenames.
    """
    missing = REQUIRED_COLUMNS.difference(results_df.columns)
    if missing:
        raise ValueError(f"results_df is missing required columns: {sorted(missing)}")
    if gap_threshold_seconds < 0:
        raise ValueError("gap_threshold_seconds must be non-negative")

    temporal_df = results_df.copy()
    temporal_df["image_path"] = temporal_df["image_path"].astype(str)
    temporal_df["filename"] = temporal_df["image_path"].map(lambda p: Path(p).name)
    temporal_df["correct"] = temporal_df["true_label"] == temporal_df["predicted_label"]

    if timestamp_col is not None:
        if timestamp_col not in temporal_df.columns:
            raise ValueError(f"Timestamp column {timestamp_col!r} was not found")
        temporal_df["timestamp"] = pd.to_numeric(temporal_df[timestamp_col], errors="raise")
    elif "timestamp" in temporal_df.columns:
        temporal_df["timestamp"] = pd.to_numeric(temporal_df["timestamp"], errors="raise")
    else:
        extractor = timestamp_extractor or _default_timestamp_extractor
        temporal_df["timestamp"] = temporal_df["image_path"].map(extractor)

    temporal_df = temporal_df.sort_values("timestamp").reset_index(drop=True)
    temporal_df["time_difference"] = temporal_df["timestamp"].diff()
    temporal_df["sequence_id"] = (
        temporal_df["time_difference"] > gap_threshold_seconds
    ).cumsum().astype(int)

    overview = temporal_df.groupby("sequence_id").agg(
        number_of_images=("filename", "count"),
        start_time=("timestamp", "min"),
        end_time=("timestamp", "max"),
        errors=("correct", lambda values: int((~values).sum())),
        accuracy=("correct", "mean"),
    )
    overview["error_rate"] = 1 - overview["accuracy"]
    return temporal_df, overview


def _get_sequence_id(temporal_df: pd.DataFrame, sequence_id: Union[int, str]) -> int:
    available = temporal_df["sequence_id"].dropna().unique().tolist()
    if not available:
        raise ValueError("No temporal sequences are available")
    if sequence_id == "most_errors":
        errors = temporal_df.groupby("sequence_id")["correct"].apply(lambda x: int((~x).sum()))
        return int(errors.idxmax())
    selected = int(sequence_id)
    if selected not in available:
        raise ValueError(f"Sequence {selected} not found. Available IDs: {sorted(available)}")
    return selected


def create_temporal_prediction_path(
    temporal_df: pd.DataFrame,
    sequence_id: Union[int, str] = "most_errors",
    threshold: float = 0.5,
    title: Optional[str] = None,
    image_size: tuple[int, int] = (420, 260),
    show: bool = True,
    on_frame_selected = None
):
    """Create an interactive probability-over-time graph with frame inspection.

    Clicking a point displays its image and the immediately preceding/following
    frames. Returns ``(interactive_figure, image_output_widget, path_data)``.
    """
    required = REQUIRED_COLUMNS | {"filename", "timestamp", "sequence_id", "correct"}
    missing = required.difference(temporal_df.columns)
    if missing:
        raise ValueError(f"temporal_df is missing columns: {sorted(missing)}")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    import plotly.graph_objects as go
    import ipywidgets as widgets
    from IPython.display import clear_output, display
    from PIL import Image as PILImage

    selected_sequence = _get_sequence_id(temporal_df, sequence_id)
    path_data = (temporal_df[temporal_df["sequence_id"] == selected_sequence]
                 .sort_values("timestamp").reset_index(drop=True).copy())
    path_data["elapsed_time"] = path_data["timestamp"] - path_data["timestamp"].min()
    path_data["outcome"] = np.where(path_data["correct"], "Correct", "Incorrect")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=path_data["elapsed_time"], y=path_data["probability_class_1"],
        mode="lines", name="Prediction path",
        line=dict(color="lightgrey", width=1.5), hoverinfo="skip"))

    for outcome, color in [("Correct", "#269B69"), ("Incorrect", "#D9534F")]:
        subset = path_data[path_data["outcome"] == outcome]
        fig.add_trace(go.Scatter(
            x=subset["elapsed_time"], y=subset["probability_class_1"],
            mode="markers", name=outcome,
            marker=dict(color=color, size=8, line=dict(color="white", width=0.5)),
            customdata=subset[["filename", "true_label", "predicted_label", "correct", "image_path"]].to_numpy(),
            hovertemplate=(
                "Time: %{x:.3f} s<br>P(Class 1): %{y:.3f}<br>"
                "Filename: %{customdata[0]}<br>True label: %{customdata[1]}<br>"
                "Predicted label: %{customdata[2]}<br>Correct: %{customdata[3]}<br>"
                "<i>Click to inspect this frame</i><extra></extra>")))

    fig.add_hline(y=threshold, line_dash="dash", line_color="orange",
                  annotation_text=f"Decision threshold ({threshold:.2f})")
    fig.update_layout(
        title=title or f"Temporal Prediction Path – Provisional Segment {selected_sequence}",
        xaxis_title="Elapsed time within segment (seconds)",
        yaxis_title="Probability of Class 1", yaxis=dict(range=[0, 1]),
        hovermode="closest", template="plotly_white",
        legend_title="Prediction outcome", height=520)

    image_output = widgets.Output()

    last_click = {
        "image_path": None,
        "timestamp": 0.0,
    }

    def display_frame_and_neighbours(image_index):
        """Display the selected frame and its immediate neighbours."""

        indices = [
            i for i in (image_index - 1, image_index, image_index + 1)
            if 0 <= i < len(path_data)
        ]

        with image_output:
            clear_output(wait=True)

            print("Selected frame and neighbouring frames")
            print("The centre image is the point you clicked.")

            panel_children = []

            for i in indices:
                row = path_data.iloc[i]

                if i == image_index:
                    label = "SELECTED FRAME"
                elif i < image_index:
                    label = "PREVIOUS FRAME"
                else:
                    label = "NEXT FRAME"

                status = "Correct" if bool(row["correct"]) else "Incorrect"

                metadata = widgets.HTML(
                    value=(
                        f"<b>{label}</b><br>"
                        f"{row['filename']}<br>"
                        f"True label: {int(row['true_label'])}<br>"
                        f"Prediction: {int(row['predicted_label'])}<br>"
                        f"P(Class 1): {float(row['probability_class_1']):.3f}<br>"
                        f"Outcome: {status}"
                    )
                )

                image_path = Path(row["image_path"])

                if image_path.is_file():
                    with PILImage.open(image_path) as source:
                        image = source.convert("RGB")
                        image.thumbnail(image_size)

                        image_buffer = BytesIO()
                        image.save(image_buffer, format="PNG")

                    image_widget = widgets.Image(
                        value=image_buffer.getvalue(),
                        format="png",
                        width=image_size[0],
                    )
                else:
                    image_widget = widgets.HTML(
                        value=f"<i>Image not found: {image_path}</i>"
                    )

                panel_children.append(
                    widgets.VBox([metadata, image_widget])
                )

            display(widgets.HBox(panel_children))

    def on_point_click(trace, points, selector):
        """Handle clicks and optionally trigger external explainability."""

        if not points.point_inds:
            return

        point_index = points.point_inds[0]
        image_path = str(trace.customdata[point_index][4])

        current_time = time.monotonic()

        # Ignore repeated events for the same frame within one second.
        if (
            image_path == last_click["image_path"]
            and current_time - last_click["timestamp"] < 1.0
        ):
            return

        last_click["image_path"] = image_path
        last_click["timestamp"] = current_time

        matching_indices = path_data.index[
            path_data["image_path"].astype(str) == image_path
        ].tolist()

        if matching_indices:
            image_index = matching_indices[0]

            # Get selected frame and its neighbours.
            selected_frame = path_data.iloc[image_index]

            neighbouring_frames = path_data.iloc[
                max(0, image_index - 1):
                min(len(path_data), image_index + 2)
            ].copy()

            # Keep the original temporal display.
            display_frame_and_neighbours(image_index)

            # Trigger optional external callback.
            if on_frame_selected is not None:
                on_frame_selected(selected_frame, neighbouring_frames)
                
    interactive_fig = go.FigureWidget(fig)

    for trace in interactive_fig.data:
        if trace.mode == "markers":
            trace.on_click(on_point_click, append=False)

    if show:
        display(interactive_fig)
        display(image_output)
        print("Frames in segment:", len(path_data))
        print("Incorrect predictions:", int((~path_data["correct"]).sum()))
        print("Segment duration (seconds):", round(float(path_data["elapsed_time"].max()), 3))

    return interactive_fig, image_output, path_data
