from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

def _make_build_ascend_layout(orig):
    def _build_ascend_layout(self, kvcaches):
        original_collect = self._collect_role_tensors

        def _collect_scoped(kvcaches, tensor_infos):
            layer_tensors = original_collect(kvcaches, tensor_infos)
            if not layer_tensors:
                return layer_tensors
            has_separate_indexer = any(
                entry.get("indexer") is not None
                for entry in layer_tensors.values()
            )
            if not has_separate_indexer:
                return layer_tensors
            from ucm.integration.vllm.ucm_connector import _get_sparse_c8_flags

            sfa_c8, _ = _get_sparse_c8_flags(self.vllm_config)
            base_tensor_count = 1 if sfa_c8 else 2
            for layer_id, entry in layer_tensors.items():
                attention = entry.get("attention")
                if attention is not None and len(attention) > base_tensor_count:
                    dropped = len(attention) - base_tensor_count
                    entry["attention"] = tuple(attention[:base_tensor_count])
                    logger.info(
                        "Ascend Shared Indexer layer %s legacy extras alias "
                        "the separate indexer cache; dropping %d alias "
                        "tensor(s).",
                        layer_id,
                        dropped,
                    )
            return layer_tensors

        self._collect_role_tensors = _collect_scoped
        try:
            return orig(self, kvcaches)
        finally:
            del self._collect_role_tensors

    return _build_ascend_layout


@when_imported("ucm.integration.vllm.ucm_connector")
def _patch(mod):
    target = getattr(mod, "SharedIndexerKVCacheLayout", None)
    if target is None or not hasattr(target, "_build_ascend_layout"):
        logger.warning(
            "Skip UCM Shared Indexer layout patch: "
            "SharedIndexerKVCacheLayout._build_ascend_layout missing"
        )
        return
    if not hasattr(target, "_collect_role_tensors"):
        logger.warning(
            "Skip UCM Shared Indexer layout patch: _collect_role_tensors missing"
        )
        return
    patch_or_inject(
        target,
        "_build_ascend_layout",
        _make_build_ascend_layout(target._build_ascend_layout),
    )
    logger.info("UCM  vLLM 0.30.0 Shared Indexer layout alias patch applied")
