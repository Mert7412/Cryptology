"""Stdlib ThreadingHTTPServer REST API and static asset server for EntropyLab."""

from __future__ import annotations

from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

from entropylab.crypto_demos import (
    run_all_demos,
    run_ecdsa_nonce_demo,
    run_iv_reuse_demo,
    run_mt19937_state_demo,
)
from entropylab.generators import CPUJitterRawGenerator, REGISTRY
from entropylab.stats import BitSequence, analyze_entropy_90b, run_all_nist_tests

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB JSON payload cap
MAX_LIVE_BITS = 1 << 20  # 1,048,576 bits max per interactive browser request


def _handle_live_test(body: dict[str, Any]) -> dict[str, Any]:
    """Run all 15 NIST SP 800-22 tests + SP 800-90B diagnostics on a generator or custom input."""
    t0 = time.perf_counter()
    alpha = float(body.get("alpha", 0.01))
    if not (0.0001 <= alpha <= 0.25):
        raise ValueError("alpha must be between 0.0001 and 0.25")

    mode = str(body.get("mode", "generator"))
    source_label = ""
    if mode == "bitstring":
        raw_bits = str(body.get("bitstring", ""))
        seq = BitSequence.from_bitstring(raw_bits)
        if seq.n_bits < 16 or seq.n_bits > MAX_LIVE_BITS:
            raise ValueError(f"Custom bitstring length must be in [16, {MAX_LIVE_BITS}] bits")
        source_label = f"Custom bitstring ({seq.n_bits} bits)"
    elif mode == "hex":
        raw_hex = "".join(str(body.get("hex_data", "")).split())
        data = bytes.fromhex(raw_hex)
        if len(data) < 2 or len(data) * 8 > MAX_LIVE_BITS:
            raise ValueError(f"Custom hex data must be between 2 and {MAX_LIVE_BITS // 8} bytes")
        seq = BitSequence.from_bytes(data)
        source_label = f"Custom hex ({seq.n_bits} bits)"
    else:
        gid = str(body.get("generator_id", "csprng_os"))
        num_bits = int(body.get("bits", 65_536))
        if num_bits < 128 or num_bits > MAX_LIVE_BITS:
            raise ValueError(f"bits must be in [128, {MAX_LIVE_BITS}]")
        seed = body.get("seed")
        spec = REGISTRY.get_spec(gid)
        gen = REGISTRY.create(gid, seed=seed if spec.seedable else None)
        seq = BitSequence.from_bytes(gen.next_bits(num_bits), num_bits)
        source_label = spec.name

    nist = run_all_nist_tests(seq, alpha=alpha)
    diag = analyze_entropy_90b(seq.data, max_lag=32) if len(seq.data) >= 4 else None
    passed_cnt = sum(1 for o in nist if o.applicable and o.passed)
    app_cnt = sum(1 for o in nist if o.applicable)

    return {
        "source": source_label,
        "n_bits": seq.n_bits,
        "alpha": alpha,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "passed_count": passed_cnt,
        "applicable_count": app_cnt,
        "nist_tests": [o.to_dict() for o in nist],
        "entropy_90b": diag.to_dict() if diag else None,
        "bitmap_hex": seq.data[:512].hex(),
    }


def _handle_jitter_ablation(body: dict[str, Any]) -> dict[str, Any]:
    """Capture live 3-stage CPU timing jitter comparison (Raw -> Von Neumann -> SHA-256)."""
    sample_bytes = min(max(int(body.get("bytes", 8192)), 1024), 32_768)
    raw_gen = CPUJitterRawGenerator()
    deltas = raw_gen.sample_deltas(8000)
    delta_hist = sorted(Counter(deltas).most_common(16), key=lambda kv: kv[0])

    stages: list[dict[str, Any]] = []
    for gid in ("trng_jitter_raw", "trng_jitter_vn", "trng_jitter_cond"):
        spec = REGISTRY.get_spec(gid)
        gen = REGISTRY.create(gid)
        t0 = time.perf_counter()
        buf = gen.next_bytes(sample_bytes)
        dt = max(1e-9, time.perf_counter() - t0)
        diag = analyze_entropy_90b(buf, max_lag=16)
        seq = BitSequence.from_bytes(buf)
        nist = run_all_nist_tests(seq, alpha=0.01)
        app = [o for o in nist if o.applicable]
        stages.append(
            {
                "generator": spec.to_dict(),
                "throughput_kb_s": (sample_bytes / 1024.0) / dt,
                "entropy_90b": diag.to_dict(),
                "nist_passed": sum(1 for o in app if o.passed),
                "nist_applicable": len(app),
                "bitmap_hex": buf[:512].hex(),
            }
        )

    return {
        "sample_bytes": sample_bytes,
        "deltas": {
            "min_ns": min(deltas),
            "median_ns": sorted(deltas)[len(deltas) // 2],
            "max_ns": max(deltas),
            "distinct_values": len(set(deltas)),
            "histogram": [{"ns": k, "count": v} for k, v in delta_hist],
        },
        "stages": stages,
    }


def _handle_demo(body: dict[str, Any]) -> dict[str, Any]:
    demo_id = str(body.get("demo_id", "all"))
    dispatch = {
        "ecdsa_nonce_attack": lambda: [run_ecdsa_nonce_demo()],
        "iv_reuse_attack": lambda: [run_iv_reuse_demo()],
        "mt19937_state_attack": lambda: [run_mt19937_state_demo()],
        "all": run_all_demos,
    }
    if demo_id not in dispatch:
        raise ValueError(f"Unknown demo_id '{demo_id}'")
    return {"demos": [r.to_dict() for r in dispatch[demo_id]()]}


def _make_handler(results_file: Path) -> type[BaseHTTPRequestHandler]:
    """Bind request handler class to the configured experiment results path."""

    class EntropyLabHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence noisy default stdout access logs during tests/CLI usage.
            del format, args

        def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError(f"Payload size must be <= {MAX_BODY_BYTES} bytes")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def _serve_static(self, rel_path: str) -> None:
            clean = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            candidate = (STATIC_DIR / clean).resolve()
            if not str(candidate).startswith(str(STATIC_DIR.resolve())) or not candidate.is_file():
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(candidate))
            content = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/generators":
                self._send_json({"generators": [s.to_dict() for s in REGISTRY.list_specs()]})
                return
            if path == "/api/experiment":
                if results_file.is_file():
                    self._send_json({"available": True, "data": json.loads(results_file.read_text(encoding="utf-8"))})
                else:
                    self._send_json({"available": False, "data": None})
                return
            if path == "/api/health":
                self._send_json({"status": "ok"})
                return
            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/test":
                    self._send_json(_handle_live_test(body))
                elif path == "/api/jitter-ablation":
                    self._send_json(_handle_jitter_ablation(body))
                elif path == "/api/demo":
                    self._send_json(_handle_demo(body))
                else:
                    self._send_json({"error": "Unknown API endpoint"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": f"Internal error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return EntropyLabHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    results_file: str | Path = "results/experiment_results.json",
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` instance without blocking."""
    return ThreadingHTTPServer((host, port), _make_handler(Path(results_file)))


def run_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    results_file: str | Path = "results/experiment_results.json",
) -> None:
    """Start the EntropyLab local web server and block until interrupted."""
    server = create_server(host=host, port=port, results_file=results_file)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
