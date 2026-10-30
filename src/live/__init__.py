"""Real-time motor-imagery decoding.

Acquires EEG over Lab Streaming Layer (or replays a recording through the same
path), reproduces the offline preprocessing exactly, classifies a sliding
window, and publishes the label as an LSL marker for the effector to consume.

    python -m src.live --list                       # what can be run
    python -m src.live --replay REC.xdf --dry-run   # no hardware needed
    python -m src.live --model 271025               # live, publishing to LSL

Programmatic use:

    from src.live import LiveConfig, load_decoder, ReplaySource, ConsoleSink, run_live
"""

from .config import LiveConfig, STREAM_CHANNEL_NAMES, UV2V
from .decoder import Decoder, available_bundles, load_decoder, resolve_bundle
from .gating import check_thresholds, gate_chunk
from .loop import LiveSession, run_live
from .sinks import ConsoleSink, LSLSink, RecordingSink
from .session_eval import (duration_confusion_and_metrics, pair_segments,
                           predictions_to_annotations, relabel_annotations,
                           to_intervals, true_label_durations,
                           window_annotations)
from .sources import LSLSource, ReplaySource

__all__ = [
    'LiveConfig', 'STREAM_CHANNEL_NAMES', 'UV2V',
    'Decoder', 'load_decoder', 'resolve_bundle', 'available_bundles',
    'gate_chunk', 'check_thresholds',
    'LiveSession', 'run_live',
    'LSLSource', 'ReplaySource',
    'LSLSink', 'ConsoleSink', 'RecordingSink',
    'to_intervals', 'pair_segments', 'predictions_to_annotations',
    'duration_confusion_and_metrics', 'true_label_durations',
    'window_annotations', 'relabel_annotations',
]
