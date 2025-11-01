from .analyzer import (_angle_deg_global, _sign_from_depth, 
                       _moving_mean, _latency_onset_time, 
                       analyze_to_files)
from .config import *
from .extractor import InMemoryExtractor
from .tracking import (extract_templates, track_points_template)
from .ps_types import Point, FrameOutput
from .utils_logging import setup_logging, clamp
from .validator import (_angle_deg_from_vec,
                        _estimate_fps_from_times,
                        validate_extraction_dict)

from .get_feature import get_features

def set_path(path_input: str, path_output: str) -> None:
    '''Function set_path.

Parameters:
    path_input: str
    path_output: str

Returns:
    None
    '''
    
    global INPUT_PATH, OUTPUT_DIR
    INPUT_PATH = path_input
    OUTPUT_DIR = path_output

    return

__all__ = [
    "get_features", "set_path"
]