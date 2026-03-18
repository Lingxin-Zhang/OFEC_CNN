"""
ofec/models — CNN refiner 模型和推理接口。
"""
from ofec.models.cnn_refiner import OFECCNNRefinerModel, ResidualBlock
from ofec.models.dataset import RefinerDataset
from ofec.models.refiner import (
    BLOCK_BITS,
    BLOCK_COLS,
    BLOCK_ROWS,
    BlockRefiner,
    CNNRefinerInference,
    RefinerSample,
    build_failure_map,
    build_failure_map_from_all_stages,
    build_input_features,
    collect_refiner_sample,
)

__all__ = [
    "BLOCK_BITS",
    "BLOCK_COLS",
    "BLOCK_ROWS",
    "BlockRefiner",
    "CNNRefinerInference",
    "OFECCNNRefinerModel",
    "RefinerDataset",
    "RefinerSample",
    "ResidualBlock",
    "build_failure_map",
    "build_failure_map_from_all_stages",
    "build_input_features",
    "collect_refiner_sample",
]
