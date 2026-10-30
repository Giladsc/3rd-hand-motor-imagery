"""The real-time decode loop.

    acquire -> buffer -> rebuild montage & reference -> filter -> gate
            -> predict -> publish

This previously existed only as a notebook cell, which meant the only deployable
artefact of the project could not be imported, tested, or run without opening
Jupyter. ``notebooks/Live_Stream.ipynb`` remains the interactive version of the
same steps, for running them cell by cell during a session.

THE INVARIANT THIS FILE EXISTS TO PROTECT. Whatever the offline pipeline did to
an epoch before the classifier saw it, this must do to a live chunk - in the
same order, with the same channel set. Any divergence shows up as degraded
online accuracy with no error and nothing in the logs to explain it. So the
montage and reference steps are not reimplemented here: it calls the very
functions the offline pipeline calls, ``preprocessing.apply_montage_and_reference``
and ``preprocessing.select_electrodes``. The channel contract is then asserted
once against the trained model's channel list (see ``decoder.Decoder``).

Two details that are easy to get wrong and expensive to debug:

* **Causal filtering.** ``phase='forward'`` throughout. A zero-phase filter
  needs future samples; online there are none, and using one offline makes
  validation optimistic in a way that does not survive deployment.
* **Buffer context.** The classifier reads the last ``window_samples``, but the
  buffer holds more. Filtering the window alone would put filter edge artifacts
  inside the data the model sees.
"""

import contextlib
import io
import logging
import time

import mne
import numpy as np

from ..preprocessing import (apply_montage_and_reference, load_montage,
                             select_electrodes)
from .config import UV2V, LiveConfig
from .gating import gate_chunk

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _quiet(enabled=True):
    """Swallow stdout from the shared preprocessing helpers.

    ``apply_montage_and_reference`` and friends print a progress banner per
    call. That is useful once per recording offline; here it fires several
    times a second and buries the decoder's own output. Silenced rather than
    removed, because the offline pipeline still wants it.
    """
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _build_stream_info(n_channels, sfreq, config):
    """MNE Info for the raw amplifier stream.

    The stream labels channels by index, so names are assigned by position from
    ``config.channel_names``. Fewer names than channels is a hard error: a
    silent mismatch would misname every electrode after the gap and quietly
    change which scalp locations the model reads.
    """
    if len(config.channel_names) < n_channels:
        raise ValueError(
            'Stream carries %d channels but only %d names are configured.'
            % (n_channels, len(config.channel_names)))
    names = list(config.channel_names[:n_channels])
    return mne.create_info(names, sfreq, 'eeg')


class LiveSession:
    """One decode session: a source, a decoder, and a sink."""

    def __init__(self, decoder, config=None, current_path=None, quiet=True):
        self.decoder = decoder
        self.quiet = quiet
        self.config = config or LiveConfig()
        self.params_dict = decoder.params_dict
        self.montage = load_montage(current_path)
        self._channels_checked = False
        self.n_chunks = 0
        self.n_gated = 0

    # -- pipeline stages -----------------------------------------------------

    def _to_raw(self, buffer_uv, info):
        """Buffer (n_samples, n_channels) in uV -> MNE Raw in volts."""
        raw = mne.io.RawArray((buffer_uv * UV2V).T, info, verbose='ERROR')
        drop = [ch for ch in self.config.non_eeg_channels if ch in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        return raw

    def _condition(self, raw):
        """Broadband + notch, then the montage/reference sequence.

        Reference handling is delegated to the shared helpers so this path and
        the offline one cannot drift; see the module docstring.
        """
        low, high = self.config.broadband_hz
        raw.filter(low, high, method=self.params_dict.get('filter_method', 'fir'),
                   phase=self.config.filter_phase, pad=0, verbose='ERROR')
        raw.notch_filter(self.config.notch_hz,
                         method=self.params_dict.get('filter_method', 'fir'),
                         phase=self.config.filter_phase, verbose='ERROR')
        raw, elecs_to_drop = apply_montage_and_reference(raw, self.montage, self.params_dict)
        selected = select_electrodes(raw, self.params_dict, elecs_to_drop)
        return raw, selected

    def _to_model_input(self, raw, selected):
        """Apply the model's own band, pick its channels, take its window."""
        if self.params_dict.get('PerformCsd'):
            raw = mne.preprocessing.compute_current_source_density(raw, verbose='ERROR')
        raw.filter(self.params_dict['LowPass'], self.params_dict['HighPass'],
                   method=self.params_dict.get('filter_method', 'iir'),
                   iir_params=dict(order=4, ftype='butter'),
                   phase=self.config.filter_phase, pad=0, verbose='ERROR')
        raw.pick(selected)

        if not self._channels_checked:
            self.decoder.assert_channel_contract(raw.ch_names)
            logger.info('channel contract OK: %d channels', len(raw.ch_names))
            self._channels_checked = True

        window = raw.get_data()[:, -self.config.window_samples:]
        return window[np.newaxis, :, :]

    # -- the loop ------------------------------------------------------------

    def run(self, source, sink, duration_s=None):
        """Consume ``source`` until it ends or ``duration_s`` elapses."""
        config = self.config
        duration_s = config.duration_s if duration_s is None else duration_s

        info = _build_stream_info(source.n_channels, source.sfreq, config)
        n_eeg = len(info['ch_names']) - len(
            [c for c in config.non_eeg_channels if c in info['ch_names']])
        buffer_uv = np.empty((0, source.n_channels))
        sample_index = 0
        previous_label = None
        started = time.time()

        for chunk, _timestamps in source.chunks(config.chunk_samples):
            if duration_s is not None and time.time() - started > duration_s:
                break

            buffer_uv = np.concatenate((buffer_uv, chunk), axis=0)
            if buffer_uv.shape[0] > config.buffer_max_samples:
                buffer_uv = buffer_uv[-config.buffer_keep_samples:]
            sample_index += len(chunk)
            if buffer_uv.shape[0] < config.window_samples:
                continue        # not enough context to classify yet

            self.n_chunks += 1
            onset_s = sample_index / source.sfreq

            with _quiet(self.quiet):
                raw = self._to_raw(buffer_uv, info)
                raw, selected = self._condition(raw)

            accept, reason = gate_chunk(raw.get_data()[:, -config.window_samples:], config)
            if not accept:
                self.n_gated += 1
                label, meta = config.noise_label, {'reason': reason}
            else:
                with _quiet(self.quiet):
                    model_input = self._to_model_input(raw, selected)
                label = str(self.decoder.predict(model_input)[0])
                meta = {}

            if not config.emit_on_change_only or label != previous_label:
                sink.emit(label, onset_s=onset_s, meta=meta)
            previous_label = label

        return {
            'chunks': self.n_chunks,
            'gated': self.n_gated,
            'eeg_channels': n_eeg,
            'elapsed_s': time.time() - started,
        }


def run_live(decoder, source, sink, config=None, current_path=None,
             duration_s=None, quiet=True):
    """Convenience wrapper: build a session and run it."""
    session = LiveSession(decoder, config=config, current_path=current_path,
                          quiet=quiet)
    return session.run(source, sink, duration_s=duration_s)
