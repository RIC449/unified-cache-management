"""UCM DeepInfer external KV prefix cache adapter package (SPI v1.0)."""

from ucm.integration.deepinfer.spi import (
    ERROR_CODES,
    KV_FORMAT_VERSION,
    SPI_METHODS,
    SPI_VERSION,
    DeepInferKVConnector,
    EventHandle,
    HandoffArtifact,
    HandoffRequest,
    HostBuffer,
    ImportResult,
    PrepareResult,
    PublishResult,
    RequestContext,
    SpiError,
    WaitHandle,
)
from ucm.integration.deepinfer.ucm_config import (
    UcmDeepInferConfig,
    load_ucm_config,
    validate_ucm_config,
)
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector

__all__ = [
    "SPI_VERSION",
    "KV_FORMAT_VERSION",
    "SPI_METHODS",
    "ERROR_CODES",
    "SpiError",
    "RequestContext",
    "PrepareResult",
    "PublishResult",
    "ImportResult",
    "HandoffRequest",
    "HandoffArtifact",
    "WaitHandle",
    "EventHandle",
    "HostBuffer",
    "DeepInferKVConnector",
    "UcmDeepInferConfig",
    "load_ucm_config",
    "validate_ucm_config",
    "DeepInferConnector",
]
