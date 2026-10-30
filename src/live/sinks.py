"""Where decoded labels go.

    LSLSink       publishes to the LSL marker stream Unity subscribes to
    ConsoleSink   prints; what ``--dry-run`` uses
    RecordingSink wraps another sink and keeps every decision for later analysis

Splitting the sink out of the loop is what makes ``--dry-run`` honest: the
decode path is byte-for-byte the same whether or not anything is listening, so a
dry run exercises the real code rather than a demo variant of it.
"""

import time


class Sink:
    """Interface: receive one decoded label."""

    def emit(self, label, onset_s=None, meta=None):
        raise NotImplementedError

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LSLSink(Sink):
    """Publish labels as LSL string markers.

    ``pylsl`` is imported lazily, so replay and dry runs work on a machine with
    no LSL runtime installed.
    """

    def __init__(self, config):
        from pylsl import StreamInfo, StreamOutlet

        info = StreamInfo(
            name=config.prediction_stream_name,
            type=config.prediction_stream_type,
            channel_count=1,
            nominal_srate=0,
            channel_format='string',
            source_id=config.prediction_source_id,
        )
        self.outlet = StreamOutlet(info)
        self.name = config.prediction_stream_name

    def emit(self, label, onset_s=None, meta=None):
        self.outlet.push_sample([str(label)])


class ConsoleSink(Sink):
    """Print each decision. Used by --dry-run and useful beside a live sink."""

    def __init__(self, stream=None, show_time=True):
        self.stream = stream
        self.show_time = show_time
        self._t0 = time.time()

    def emit(self, label, onset_s=None, meta=None):
        stamp = ''
        if self.show_time:
            when = onset_s if onset_s is not None else time.time() - self._t0
            stamp = '[%8.2fs] ' % when
        extra = ''
        if meta:
            extra = '   (%s)' % ', '.join('%s=%s' % kv for kv in sorted(meta.items()))
        line = '%s%-12s%s' % (stamp, label, extra)
        if self.stream is None:
            print(line, flush=True)
        else:
            self.stream.write(line + '\n')


class RecordingSink(Sink):
    """Pass through to another sink while keeping every decision in memory.

    Lets a replay run be summarised at the end - how many chunks were gated out,
    what the label distribution looked like - without the loop knowing anything
    about reporting.
    """

    def __init__(self, inner=None):
        self.inner = inner
        self.events = []

    def emit(self, label, onset_s=None, meta=None):
        self.events.append({'label': label, 'onset_s': onset_s, 'meta': meta or {}})
        if self.inner is not None:
            self.inner.emit(label, onset_s=onset_s, meta=meta)

    def labels(self):
        return [event['label'] for event in self.events]

    def counts(self):
        tally = {}
        for label in self.labels():
            tally[label] = tally.get(label, 0) + 1
        return dict(sorted(tally.items(), key=lambda kv: -kv[1]))

    def close(self):
        if self.inner is not None:
            self.inner.close()
