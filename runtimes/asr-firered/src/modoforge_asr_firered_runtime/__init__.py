"""modoforge-asr-firered-runtime — standalone FireRed ASR + VAD runtime.

Hosts FireRedASR and FireRedVAD behind a CLI contract on Linux + CUDA.
Isolated from the main repo's `.venv` because torch/CUDA wheels, Kaldi
feature dependencies and the FireRed upstream code cannot share
dependency space with other runtimes.
"""

__version__ = "0.1.0"
