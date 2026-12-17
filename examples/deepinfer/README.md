# DeepInfer × UCM Phase 1 Local Validation

Phase 1 implements the pure-Python UCM prefix-cache adaptation for DeepInfer (`ucm/integration/deepinfer/`), the minimal DeepInfer serving SPI & mock loop (`DeepInfer/deepinfer/serving/`), 5 paired profiles, and this local CPU verification suite.

## Prerequisites
- Python 3.10+ (tested on Python 3.12.10, Windows CPU)
- Runtime: **pure Python standard library** (zero mandatory third-party deps)
- Dev/Test: `pytest` (optional: `PyYAML`, optional P1-ext: `xxhash`)

## Quick Start

### Windows PowerShell
```powershell
.\examples\deepinfer\run_local_validation.ps1
```

### Linux / macOS
```bash
bash examples/deepinfer/run_local_validation.sh
```

### Individual Commands
```powershell
$env:PYTHONPATH = "D:\deepinfer\unified-cache-management;D:\deepinfer\DeepInfer"
python -c "import ucm, ucm.integration.deepinfer, deepinfer, deepinfer.serving; print('OK')"
python examples/deepinfer/config_validator.py
python -m pytest examples/deepinfer/ -v
python examples/deepinfer/probe_store.py
python examples/deepinfer/validate_local.py
```

## Outputs
- `examples/deepinfer/reports/status.json`: Appendix F compliant report (`exit_code == 0` when `p0_fail == 0` and `p0_unallowed_skip_or_degraded == 0`)
- `examples/deepinfer/reports/pytest.log`: Full unit + dual-repo SPI contract test log
- `examples/deepinfer/reports/probe_store.json`: Multiprocess concurrent write + `os._exit(9)` crash-injection report
- `examples/deepinfer/reports/prometheus_sample.txt`: Appendix D Prometheus exposition snapshot

## Scope & Known Limits (Phase 1)
- **Windows-only allowed SKIPs**: POSIX directory `fsync`, `0700`/`0600` modes, and `O_DIRECT` are recorded as `SKIP` with `allowed_skip_ref` on Windows and must be re-verified on Linux/Ascend 950 at the start of Phase 2.
- **P1-ext**: `xxh3_64` requires optional `xxhash` (raises `CHECKSUM_ALGO_UNSUPPORTED` when absent); ZOS decode is validated in mock mode.
- **Deferred to Phase 2/3**: Real DeepInfer `LLMEngine` / HBM / `StateBlock` integration, P/D handoff (`export_handoff`/`import_handoff` throw `HANDOFF_NOT_ENABLED`), encryption (`allow_plaintext=false` fails closed at runtime in Phase 1), multi-node lease GC, and Ascend 950 hardware benchmarks.
