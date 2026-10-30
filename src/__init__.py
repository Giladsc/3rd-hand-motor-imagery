"""Motor-imagery BCI pipeline: preprocessing, decoding, analysis, live control.

Submodules are imported explicitly rather than star-imported, so that importing
the package does not drag in the analysis and training stacks (and their heavy
dependencies) when all a caller wants is, say, the participant registry:

    from src import subject_ids
    from src.preprocessing import EEG_Preprocessing
    from src.live import run_live

``src.live`` is deliberately not imported here - it pulls in ``pylsl``, which is
only needed on the acquisition machine.
"""

from . import subject_ids
from . import mne_import_xdf
from . import preprocessing
from . import training
from . import evaluation
from . import group_analysis
from . import group_analysis_full_epoch
from . import tfr_batch

__all__ = [
    'subject_ids',
    'mne_import_xdf',
    'preprocessing',
    'training',
    'evaluation',
    'group_analysis',
    'group_analysis_full_epoch',
    'tfr_batch',
]
