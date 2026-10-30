"""Where the decode loop gets its samples from.

Two sources behind one interface, so the loop body is identical for both:

    LSLSource      the live amplifier, over Lab Streaming Layer
    ReplaySource   an .xdf recording, played back chunk by chunk

The replay path exists so the decoder can be exercised, and its behaviour
inspected, without an EEG cap and amplifier in the room. That is worth the small
abstraction on its own, but the important part is that replay is not a
reimplementation: the .xdf was recorded FROM this same LSL stream, with the same
67 channels in the same order and the same microvolt units, so the samples the
loop sees are the samples it would have seen live. A bug in preprocessing,
gating or the channel contract reproduces under replay.

Each source yields ``(chunk, timestamps)`` where ``chunk`` has shape
``(n_samples, n_channels)`` in MICROVOLTS - the amplifier's native units. The
loop converts to volts once, at the point it hands data to MNE.

``ReplaySource`` additionally exposes the recording's marker stream
(``markers``, ``ground_truth``), which is what makes a replay scoreable rather
than merely runnable: see ``session_eval``.
"""

import time

import mne
import numpy as np


class Source:
    """Interface: iterate chunks until the source is exhausted or time is up."""

    sfreq = None
    n_channels = None

    def chunks(self, chunk_samples):
        raise NotImplementedError

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LSLSource(Source):
    """The live amplifier stream.

    ``pylsl`` is imported lazily so that importing this module - and therefore
    running ``--replay`` - does not require the LSL runtime to be installed.
    """

    def __init__(self, stream_type='EEG', timeout=10.0, name=None):
        from pylsl import StreamInlet, resolve_byprop

        prop, value = ('name', name) if name else ('type', stream_type)
        streams = resolve_byprop(prop, value, timeout=timeout)
        if not streams:
            raise RuntimeError(
                'No LSL stream with %s=%r found within %.0fs. Is the amplifier '
                'streaming?' % (prop, value, timeout))
        self.inlet = StreamInlet(streams[0])
        info = self.inlet.info()
        self.sfreq = float(info.nominal_srate())
        self.n_channels = int(info.channel_count())
        self.name = info.name()
        self.inlet.flush()

    def chunks(self, chunk_samples):
        while True:
            data, timestamps = self.inlet.pull_chunk(max_samples=chunk_samples)
            if not timestamps:
                time.sleep(0.001)
                continue
            yield np.asarray(data, dtype=float), np.asarray(timestamps, dtype=float)

    def close(self):
        try:
            self.inlet.close_stream()
        except Exception:
            pass


class ReplaySource(Source):
    """An .xdf recording, played back through the same interface.

    Parameters
    ----------
    path : str or Path
    realtime : bool
        Sleep between chunks so playback runs at the recording's own pace.
        Off by default: for checking the pipeline, running as fast as the CPU
        allows is what you want. Turn it on to observe timing behaviour.
    start_s, max_seconds : float or None
        Skip into, and limit the length of, the replayed segment.
    """

    def __init__(self, path, realtime=False, start_s=0.0, max_seconds=None):
        import pyxdf

        streams, _ = pyxdf.load_xdf(str(path))
        eeg = [s for s in streams if s['info']['type'][0].upper() == 'EEG']
        if not eeg:
            raise ValueError(
                'No EEG stream in %s (found: %s)'
                % (path, [s['info']['type'][0] for s in streams]))
        stream = eeg[0]

        self.path = path
        self.data = np.asarray(stream['time_series'], dtype=float)
        self.timestamps = np.asarray(stream['time_stamps'], dtype=float)
        self.sfreq = float(stream['info']['nominal_srate'][0])
        self.n_channels = self.data.shape[1]
        self.name = stream['info']['name'][0]
        self.realtime = realtime

        first = int(start_s * self.sfreq)
        last = (first + int(max_seconds * self.sfreq)) if max_seconds else len(self.data)
        self.data = self.data[first:last]
        self.timestamps = self.timestamps[first:last]

        # Marker stream, kept so a replay can be SCORED and not just run. Held
        # as raw (timestamp, label) pairs on the XDF clock; `markers` puts them
        # on the replayed segment's clock, which is the one the loop stamps
        # decisions with.
        self._marker_events = [
            (float(timestamp), str(sample[0] if isinstance(
                sample, (list, tuple, np.ndarray)) else sample))
            for marker_stream in streams
            if marker_stream['info']['type'][0] in ('Markers', 'Events')
            for timestamp, sample in zip(marker_stream['time_stamps'],
                                         marker_stream['time_series'])
        ]

    @property
    def duration_s(self):
        return len(self.data) / self.sfreq if self.sfreq else 0.0

    @property
    def markers(self):
        """Recorded event markers as zero-duration :class:`mne.Annotations`.

        Onsets are relative to the first sample of the REPLAYED SEGMENT, not of
        the file, so they share a zero with the ``onset_s`` the loop stamps its
        decisions with - ``--start`` shifts both or neither. Markers falling
        outside the segment are dropped.

        Durations are zero because that is how the paradigm recorded them: they
        are cue onsets, not intervals. Scoring needs intervals, which is what
        :meth:`ground_truth` builds.
        """
        if len(self.timestamps) == 0 or not self._marker_events:
            return mne.Annotations([], [], [])

        origin = float(self.timestamps[0])
        end = self.duration_s
        onsets, labels = [], []
        for timestamp, label in sorted(self._marker_events):
            onset = timestamp - origin
            if 0.0 <= onset <= end:
                onsets.append(onset)
                labels.append(label)
        return mne.Annotations(onsets, [0.0] * len(onsets), labels)

    def ground_truth(self, drop=('Beep', 'Rating', 'Long Break')):
        """Scoreable ground truth: cue markers expanded into labelled spans.

        Each marker's label is taken to hold until the next marker, which is
        what ``preprocessing.expand_triggers_to_events`` already does for the
        offline path - reused here rather than reimplemented, so live scoring
        and offline epoching agree on where a trial starts and stops.

        ``ClosePalm`` is canonicalised to ``MiddleHand`` via the same
        ``EVENT_LABEL_ALIASES`` the offline pipeline uses, so a legacy recording
        scores against a model trained on the current names instead of
        producing an empty diagonal.

        Parameters
        ----------
        drop : iterable of str
            Markers that are not classes. The defaults are the paradigm's
            structural cues: ``Beep`` (audio cue), ``Rating`` (post-trial
            self-report) and ``Long Break``. Their time is EXCLUDED from
            scoring rather than counted as rest - the participant is not doing
            the task then, so neither reward nor penalty is meaningful.

        Returns
        -------
        mne.Annotations
            Empty if the recording has no marker stream.
        """
        # Imported here, not at module scope: src.preprocessing pulls in
        # sklearn, seaborn and pyriemann, and a replay run that is not being
        # scored should not pay for them.
        from ..preprocessing import EVENT_LABEL_ALIASES, expand_triggers_to_events
        from .session_eval import relabel_annotations

        markers = self.markers
        if len(markers) == 0:
            return markers

        # Expand BEFORE dropping. A cue's span runs to the next marker of any
        # kind, so dropping 'Beep' first would stretch the preceding 'Rest'
        # across the cue and score the decoder on time the participant spent
        # listening. Dropping afterwards leaves that stretch as an unscored
        # GAP, which is what it is.
        spans = expand_triggers_to_events(markers, recording_end=self.duration_s,
                                          use_raw_timebase=False)
        return relabel_annotations(spans, mapping=EVENT_LABEL_ALIASES,
                                   drop=list(drop))

    def chunks(self, chunk_samples):
        period = chunk_samples / self.sfreq if self.sfreq else 0.0
        for start in range(0, len(self.data), chunk_samples):
            stop = start + chunk_samples
            chunk = self.data[start:stop]
            if len(chunk) < chunk_samples:
                break            # drop the ragged tail rather than pad it
            if self.realtime:
                time.sleep(period)
            yield chunk, self.timestamps[start:stop]
