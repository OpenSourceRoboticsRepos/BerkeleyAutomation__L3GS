# CPU-only verification stub. The real tinycudann raises EnvironmentError (not
# ImportError) at import time when no CUDA device is visible, which breaks the
# `try: import tinycudann except ImportError` guards in nerfstudio and
# l3gs/fields/gaussian_lerf_field.py. docker/verify_cpu.sh puts this directory
# first on PYTHONPATH *only* when torch.cuda.is_available() is False.
raise ImportError("tinycudann stub: no CUDA device (CPU verification mode)")
