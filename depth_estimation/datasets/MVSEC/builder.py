from .basic import Histogram
from .basic import TimeSurface
from .basic import VoxelGrid


EVENT_REPRS = {
    'Histogram': Histogram,
    'TimeSurface': TimeSurface,
    'VoxelGrid': VoxelGrid,
}

def build_eventrepr(param):
    param = param.copy()
    name = param.pop('type')
    cls = EVENT_REPRS[name]
    return cls(**param)