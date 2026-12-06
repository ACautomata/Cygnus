"""verl custom-sampler entry point for the deferred scoring adapter.

verl loads ``trainer.v1.sampler.custom_sampler.path`` with
``importlib.util.module_from_spec`` and does not register that module in
``sys.modules``. Python 3.10 dataclasses fail in that situation, so this file
contains no dataclass of its own: it re-exports the adapter from a normally
imported module, whose classes are registered correctly.
"""

from cygnus.adapters.deferred_scoring import CygnusDeferredScoringReplayBuffer

__all__ = ["CygnusDeferredScoringReplayBuffer"]
