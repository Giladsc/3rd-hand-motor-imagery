"""Configuration for the real-time decode loop.

Every tunable the loop reads lives here rather than as a bare literal in the
loop body, so the acquisition settings can be inspected, logged next to a
session's output, and changed without editing control flow.

The values are the ones the loop was actually run with; the amplifier-side ones
(``n_stream_channels``, ``non_eeg_channels``, ``stream_channel_names``) describe
the LiveAmp stream this project records from and are not free parameters.
"""

from dataclasses import dataclass, field, asdict

# Channel labels of the 67-channel amplifier stream, in stream order. The stream
# carries them as bare indices ('0'...'66'), so the loop renames by position.
# FCz is absent by construction: it is the amplifier's online reference and is
# reconstructed downstream by preprocessing.apply_montage_and_reference.
STREAM_CHANNEL_NAMES = [
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7",
    "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4",
    "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3",
    "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4",
    "PO8", "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8",
    "F6", "AF8", "AF4", "F2", "Iz", "ACC_X", "ACC_Y", "ACC_Z",
]

NON_EEG_CHANNELS = ("ACC_X", "ACC_Y", "ACC_Z")

# The amplifier streams microvolts; MNE works in volts.
UV2V = 1e-6


@dataclass
class LiveConfig:
    """Everything the decode loop needs that is not the model itself."""

    # --- acquisition ---
    chunk_samples: int = 55
    """Samples pulled per iteration. At 500 Hz this is a ~110 ms cadence."""

    window_samples: int = 1000
    """Samples the classifier sees, taken from the end of the buffer (~2 s)."""

    buffer_max_samples: int = 3000
    """Ring-buffer cap. Once exceeded the buffer is trimmed to
    ``buffer_keep_samples``; the excess only exists so filtering has edge
    context beyond the classification window."""

    buffer_keep_samples: int = 2000

    duration_s: float = 1800.0
    """Wall-clock run length. ``None`` runs until interrupted."""

    # --- artifact gate (microvolts; see gating.gate_chunk) ---
    max_abs_uv: float = 75.0
    """Per-channel amplitude cap."""

    min_std_uv: float = 1.0
    """Below this a channel is treated as flatlined/disconnected."""

    max_std_uv: float = 50.0
    """Above this a channel is treated as an EMG burst."""

    max_bad_frac: float = 0.20
    """Reject the whole chunk once this fraction of channels is bad."""

    # --- broadband conditioning applied before the model's own band ---
    broadband_hz: tuple = (1.0, 100.0)
    notch_hz: float = 50.0
    filter_phase: str = "forward"
    """Causal filtering. A zero-phase filter would use future samples, which do
    not exist online - and would make offline validation optimistic."""

    # --- streams ---
    prediction_stream_name: str = "Prediction_stream"
    prediction_stream_type: str = "Markers"
    prediction_source_id: str = "3rd_arm_mi_decoder"

    # --- behaviour ---
    emit_on_change_only: bool = True
    """Publish only when the decoded label differs from the previous one, so
    the consumer receives transitions rather than a label per chunk."""

    noise_label: str = "Noise"
    """Emitted when the artifact gate rejects a chunk. It is deliberately a
    real label rather than silence: downstream needs to distinguish 'no
    intention detected' from 'signal unusable'."""

    channel_names: list = field(default_factory=lambda: list(STREAM_CHANNEL_NAMES))
    non_eeg_channels: tuple = NON_EEG_CHANNELS

    def as_dict(self):
        """Plain dict, for logging alongside a session's output."""
        return asdict(self)
