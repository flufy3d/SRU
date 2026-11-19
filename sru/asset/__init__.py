"""SRU 资产子包：VRM 读取、资产格式、读资产 -> 渲染参数。"""

from .vrm import load_vrm, VRMModel
from .textures import disp_edge_of, render_kwargs

__all__ = ["load_vrm", "VRMModel", "render_kwargs", "disp_edge_of"]
