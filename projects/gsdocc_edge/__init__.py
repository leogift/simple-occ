#---------------------------------------------------------------------------------------#
# GSDOCC edge: NPU-friendly occupancy network, laid out like projects/lanesegnet.        #
#---------------------------------------------------------------------------------------#
"""Project entry point.

Mirrors ``projects/lanesegnet``: the upstream ``mmdet3d`` tree is left untouched and all
project code lives here. ``configs/`` holds the sole config; ``custom_imports`` in it
imports this package so the registries in ``mmdet3d.models`` are populated.
"""

from .models import *      # noqa: F401,F403
from .datasets import *    # noqa: F401,F403
from .utils import *       # noqa: F401,F403
