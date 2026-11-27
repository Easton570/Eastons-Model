"""Start an isolated loopback FastAPI candidate with the approved fact router."""

import argparse
import hashlib
import socket
from pathlib import Path

from grounded_persona import DEFAULT_RELEASE_BUNDLE, GroundedResponder
from qwen_runtime import DEFAULT_MODEL_PATH, QwenRuntime, completed_training_status
from server import create_app


PROMPT_PATH = Path(__file__).with_name("semantic_transfer_system.en.txt")
C_ADAPTER = PROMPT_PATH.parents[1] / "previews" / "semantic-transfer-c"
C_SHA256 = "fbd66f07f5e3a198351b9d2d290c370a0ac5e2f1b6fef4cd178a98bc1c679c1e"


def candidate(model, adapter, *, fact_mode="grounded"):
    if fact_mode not in {"off", "grounded"}:
        raise ValueError("Choose grounded or off.")
    is_c = adapter is not None and Path(adapter).resolve() == C_ADAPTER.resolve()
    if is_c and hashlib.sha256((C_ADAPTER / "adapters.safetensors").read_bytes()).hexdigest() != C_SHA256:
        raise ValueError("Preview C weights failed SHA-256 verification.")
    runtime = QwenRuntime(model, adapter_path=adapter, system_prompt_path=PROMPT_PATH)
    runtime.info["experiment_arm"] = "adapted" if adapter else "base"
    if is_c:
        runtime.info.update(experiment_arm="C", adapter_sha256=C_SHA256)
    if fact_mode == "off":
        return runtime
    router = GroundedResponder(DEFAULT_RELEASE_BUNDLE)
    runtime.grounded_responder = router
    runtime.training_status = completed_training_status(model)
    runtime.info.update(
        fact_mode="grounded-experiment", fact_bundle=router.manifest["bundle_version"],
    )
    return runtime


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--preview-c", action="store_true", help="Use the published, closed-book C adapter.")
    options.add_argument("--adapter", type=Path, help="A reviewed experiment checkpoint directory.")
    parser.add_argument("--facts", choices=("grounded", "off"), default="grounded",
                        help="Use off for closed-book answers with the same web interface.")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    if args.port == 8000 or not 1 <= args.port <= 65535:
        parser.error("Choose a separate candidate port in the valid TCP range.")
    if args.preview_c:
        args.adapter = C_ADAPTER
        args.facts = "off"
        for port in (8000, args.port):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    parser.error(f"Port {port} is occupied. Stop the existing local service before loading Preview C.")
    app = create_app(runtime_loader=lambda: candidate(args.model, args.adapter, fact_mode=args.facts))
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
