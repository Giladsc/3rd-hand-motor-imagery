"""Command-line entry point for the real-time decoder.

    python -m src.live --list
    python -m src.live --replay Recordings/<file>.xdf --dry-run
    python -m src.live --replay Recordings/<file>.xdf --score
    python -m src.live --model 271025
"""

import argparse
import logging
import sys
from pathlib import Path

from .config import LiveConfig
from .decoder import available_bundles, load_decoder, resolve_bundle
from .loop import LiveSession
from .session_eval import (duration_confusion_and_metrics,
                           predictions_to_annotations, relabel_annotations,
                           true_label_durations)
from .sinks import ConsoleSink, LSLSink, RecordingSink
from .sources import LSLSource, ReplaySource

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def print_score(source, sink, decoder, config):
    """Score a finished replay against the recording's own markers.

    Returns False (and explains why) if the recording carries no markers to
    score against, which is the one way this can legitimately fail.
    """
    # Lazy: src.preprocessing pulls in sklearn, seaborn and pyriemann, and a
    # run that is not being scored should not pay for them.
    from ..preprocessing import EVENT_LABEL_ALIASES

    # A model's classes are whatever vocabulary it was TRAINED on, which for
    # older bundles is the legacy one ('ClosePalm' rather than 'MiddleHand').
    # Ground truth gets canonicalised, so the model's labels have to go through
    # the same map - otherwise a legacy bundle scores an all-zero diagonal
    # against truth that says the same thing by its newer name.
    model_classes = decoder.classes or []
    canonical = [EVENT_LABEL_ALIASES.get(label, label) for label in model_classes]

    # Markers that are structure rather than intent are dropped - unless this
    # model was trained to predict one of them, in which case it is a class
    # here too and dropping it would hide real mistakes.
    drop = [marker for marker in ('Beep', 'Rating', 'Long Break')
            if marker not in canonical]

    truth = source.ground_truth(drop=drop)
    if len(truth) == 0:
        print('\nNo marker stream in this recording - nothing to score against.')
        return False

    # The loop stamps each decision with the sample its window ENDED on, so
    # every label has to be shifted back by one window length before it can be
    # laid alongside ground truth. Without this the decoder is charged for a
    # ~2 s delay that is an artefact of the timestamping, not of its behaviour.
    label_lag_s = config.window_samples / source.sfreq
    predictions = relabel_annotations(
        predictions_to_annotations(sink.events, session_end_s=source.duration_s,
                                   label_lag_s=label_lag_s),
        mapping=EVENT_LABEL_ALIASES)

    # Score over what the model can actually emit; anything else would add rows
    # that can only ever be empty.
    labels = list(dict.fromkeys(canonical)) or sorted(set(truth.description))

    confusion, _, _, metrics = duration_confusion_and_metrics(
        predictions, truth, labels)

    # Ground truth this model has no class for. Not an abstention and not an
    # error - the question was never put to it - so it cannot appear anywhere
    # in the matrix. It still has to be said out loud: a bundle trained on a
    # different paradigm than the recording will quietly score a fraction of
    # the session and report full coverage of it.
    all_totals, all_overall = true_label_durations(truth)
    unscorable = {label: seconds for label, seconds in all_totals.items()
                  if label not in labels and seconds > 0}

    print('\nScored against %s (%.1fs of marked ground truth, lag %.2fs)'
          % (Path(source.path).name, all_overall, label_lag_s))
    print('\nseconds, rows = truth:')
    print(confusion.round(1).to_string())
    print('\naccuracy %.3f   kappa %.3f   macro F1 %.3f   on %.1fs'
          % (metrics['accuracy'], metrics['kappa'],
             metrics['macro']['f1'], metrics['total_seconds']))
    for label in labels:
        per_class = metrics['per_class'][label]
        print('  %-14s precision %.3f  recall %.3f  f1 %.3f  (%.1fs)'
              % (label, per_class['precision'], per_class['recall'],
                 per_class['f1'], per_class['support_seconds']))

    # Two different ways of being absent, and the numbers above hide both:
    # abstaining (Noise/Nothing/Indecisive, which excluded_seconds catches) and
    # emitting nothing at all (which only the ground-truth totals reveal).
    if metrics['excluded_seconds']:
        print('\nabstained: %s'
              % ', '.join('%s=%.1fs' % kv
                          for kv in metrics['excluded_seconds'].items()))
    print('\ncommitted to a class over %.1f%% of the marked time it emitted on'
          % (100.0 * metrics['covered_fraction']))
    if all_overall > 0:
        print('scored %.1fs of %.1fs of marked ground truth (%.1f%%)'
              % (metrics['total_seconds'], all_overall,
                 100.0 * metrics['total_seconds'] / all_overall))
    if unscorable:
        print('NOT SCORABLE - %s has no class for: %s'
              % (decoder.name or 'this model',
                 ', '.join('%s=%.1fs' % kv for kv in
                           sorted(unscorable.items(), key=lambda kv: -kv[1]))))
        print('  This bundle was trained on a different label set than the '
              'recording uses.')
    return True


def build_parser():
    parser = argparse.ArgumentParser(
        prog='python -m src.live',
        description='Real-time motor-imagery decoding over LSL, or replayed '
                    'from a recording through the identical code path.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Replay needs no EEG hardware, which makes it the way to check '
               'a model, inspect the artifact gate, or reproduce a session.')

    source = parser.add_argument_group('source')
    source.add_argument('--replay', metavar='XDF',
                        help='replay this .xdf instead of reading a live stream')
    source.add_argument('--realtime', action='store_true',
                        help='pace replay at the recording\'s own rate '
                             '(default: as fast as possible)')
    source.add_argument('--start', type=float, default=0.0, metavar='SEC',
                        help='skip this far into the recording')
    source.add_argument('--seconds', type=float, default=None, metavar='SEC',
                        help='stop after this much data')
    source.add_argument('--stream-type', default='EEG',
                        help='LSL stream type to acquire from (default: EEG)')

    model = parser.add_argument_group('model')
    model.add_argument('--model', metavar='STEM',
                       help='decoder bundle stem in Models/, e.g. 271025. '
                            'Defaults to the newest complete bundle.')
    model.add_argument('--models-dir', default=None,
                       help='where bundles live (default: <repo>/Models)')

    out = parser.add_argument_group('output')
    out.add_argument('--dry-run', action='store_true',
                     help='print decisions instead of publishing to LSL')
    out.add_argument('--score', action='store_true',
                     help='replay only: score the run against the recording\'s '
                          'own markers (duration-weighted confusion matrix, '
                          'accuracy, kappa, and how much time was gated out)')
    out.add_argument('--list', action='store_true',
                     help='list available decoder bundles and exit')
    out.add_argument('-v', '--verbose', action='store_true')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format='%(levelname)s %(name)s: %(message)s')

    models_dir = Path(args.models_dir) if args.models_dir else PROJECT_ROOT / 'Models'

    if args.score and not args.replay:
        print('--score needs --replay: a live stream has no recorded ground '
              'truth to score against.', file=sys.stderr)
        return 2

    if args.list:
        if not models_dir.exists():
            print('No Models/ directory at %s' % models_dir)
            return 1
        bundles = available_bundles(models_dir)
        if not bundles:
            print('No complete decoder bundles in %s.' % models_dir)
            print('A bundle is a model, its channel list and its params_dict.')
            return 1
        print('Decoder bundles in %s (newest first):' % models_dir)
        for stem in bundles:
            paths = resolve_bundle(models_dir, stem)
            print('  %-12s %s' % (stem, paths['model'].name))
        return 0

    # ---- decoder ----
    stem = args.model
    if stem is None:
        bundles = available_bundles(models_dir)
        if not bundles:
            print('No decoder bundle found in %s. Try --list.' % models_dir,
                  file=sys.stderr)
            return 1
        stem = bundles[0]
        print('Using newest bundle: %s' % stem)
    try:
        paths = resolve_bundle(models_dir, stem)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    decoder = load_decoder(paths['model'], paths['picks'], paths['params'], name=stem)
    print('Decoder %s: %d channels, band %s-%s Hz, CSD=%s'
          % (stem, len(decoder.picks),
             decoder.params_dict.get('LowPass'), decoder.params_dict.get('HighPass'),
             bool(decoder.params_dict.get('PerformCsd'))))

    # ---- source ----
    if args.replay:
        replay_path = Path(args.replay)
        if not replay_path.exists():
            print('No such recording: %s' % replay_path, file=sys.stderr)
            return 1
        source = ReplaySource(replay_path, realtime=args.realtime,
                              start_s=args.start, max_seconds=args.seconds)
        print('Replaying %s: %d channels @ %.0f Hz, %.1fs'
              % (replay_path.name, source.n_channels, source.sfreq, source.duration_s))
    else:
        source = LSLSource(stream_type=args.stream_type)
        print('Acquiring from LSL stream %r: %d channels @ %.0f Hz'
              % (source.name, source.n_channels, source.sfreq))

    # ---- sink ----
    config = LiveConfig()
    if args.dry_run or args.replay:
        inner = ConsoleSink()
        if args.dry_run:
            print('Dry run: decisions printed, nothing published to LSL.')
    else:
        inner = LSLSink(config)
        print('Publishing to LSL stream %r' % config.prediction_stream_name)
    sink = RecordingSink(inner)

    duration = None if args.replay else config.duration_s
    session = LiveSession(decoder, config=config, current_path=PROJECT_ROOT,
                          quiet=not args.verbose)
    try:
        with source, sink:
            stats = session.run(source, sink, duration_s=duration)
    except KeyboardInterrupt:
        print('\nInterrupted.')
        stats = {'chunks': session.n_chunks, 'gated': session.n_gated,
                 'elapsed_s': float('nan')}

    print('\n%d windows classified, %d gated out as artifact (%.1f%%), %.1fs'
          % (stats['chunks'], stats['gated'],
             100.0 * stats['gated'] / max(stats['chunks'], 1), stats['elapsed_s']))
    counts = sink.counts()
    if counts:
        print('transitions emitted: %s'
              % ', '.join('%s=%d' % kv for kv in counts.items()))

    if args.score:
        print_score(source, sink, decoder, config)
    return 0


if __name__ == '__main__':
    sys.exit(main())
