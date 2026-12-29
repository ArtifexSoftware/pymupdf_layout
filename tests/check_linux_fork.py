"""Exercise installed Linux wheels after warming the parent's native thread pools."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory


def consume(text):
    return os.getpid(), text


def convert(inputs, workers, **kwargs):
    import pymupdf4llm

    results = list(
        pymupdf4llm.convert_batch(
            inputs, workers=workers, backend="md", consumer=consume, **kwargs
        )
    )
    if len(results) != len(inputs):
        raise AssertionError("Incomplete batch")
    outputs = []
    for r in results:
        if not r.success:
            raise RuntimeError(r.error)
        pid, text = r.output
        if (pid == os.getpid()) != (workers == 1):
            raise AssertionError("Wrong process for conversion")
        outputs.append((Path(r.input).name, text))
    return sorted(outputs)


def check_child(action):
    """Run an operation in a real child without Python's normal finalizers."""
    import traceback

    pid = os.fork()
    if pid == 0:
        try:
            action()
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    if os.waitpid(pid, 0)[1] != 0:
        raise AssertionError("Fork child failed")


def check(fixture, method):
    mp.set_start_method(method)
    from runpy import run_path

    import pymupdf
    from pymupdf.layout import DocumentLayoutAnalyzer as adapter

    scan = run_path(str(Path(__file__).with_name("check_release_host.py")))["scan"]
    with TemporaryDirectory() as tmp:
        image = Path(tmp) / "scanned.pdf"
        image.write_bytes(scan(pymupdf))
        inputs = [str(fixture), str(image)]
        expected = convert(inputs, 1)
        texts = dict(expected)
        if "|" not in texts[fixture.name] or "12345" not in texts[image.name]:
            raise AssertionError("Missing reference table or OCR")
        native = adapter.get_model().session_s1.rust
        if native.calls == 0:
            raise AssertionError("Expected warmed Rust session")

        if method == "fork":

            def destroy():
                # The child exits immediately. Its Python finalizer must not
                # attempt a second destruction of this inherited C handle.
                if native.lib.mr_v1_session_destroy(native.ctx) != 0:
                    raise AssertionError("Failed to destroy inherited session")

            def replay():
                if convert(inputs, 1) != expected:
                    raise AssertionError("Inherited session changed results")
                if parallel and len(os.listdir("/proc/self/task")) < 2:
                    raise AssertionError("Child did not create its own workers")

            def nested():
                replay()
                check_child(replay)
                replay()

            parallel = len(os.listdir("/proc/self/task")) > 1
            check_child(destroy)
            check_child(nested)

        for options in ({}, {"streaming": True}, {"persistent": True}):
            if convert(inputs * 2, 2, **options) != sorted(expected * 2):
                raise AssertionError(f"Changed {method} output with {options}")
        if convert(inputs, 1) != expected:
            raise AssertionError("Parent session changed after pool shutdown")
        print(
            json.dumps(
                dict(
                    method=method,
                    cpu=os.getenv("PYMUPDF_LAYOUT_CPU", "auto"),
                    threads=os.getenv("PYMUPDF_LAYOUT_THREADS", "default"),
                    digest=hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                )
            ),
            flush=True,
        )


def run_case(fixture, method, cpu, threads, timeout):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYMUPDF_LAYOUT_") and k != "MURUNTIME_LIBRARY"
    }
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if threads:
        env["PYMUPDF_LAYOUT_THREADS"] = str(threads)
    if cpu:
        env["PYMUPDF_LAYOUT_CPU"] = cpu
    with subprocess.Popen(
        [sys.executable, "-I", "-B", __file__, str(fixture), "--case", method],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        try:
            log, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            # The supervisor owns this isolated process group, including
            # children stalled in a native wait.
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise TimeoutError(f"Stalled {method} with {cpu=} and {threads=}") from exc
        if proc.returncode:
            raise RuntimeError(log[-3000:])
        return json.loads(log.splitlines()[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--case", choices=("fork", "spawn", "forkserver"))
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per case")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Requires Linux")
    if args.case:
        check(args.fixture.resolve(), args.case)
    else:
        cases = [("fork", None, None), ("fork", "portable", 2)]
        if args.extended:
            cases.extend(
                [("fork", None, 1), ("spawn", None, 2), ("forkserver", None, 2)]
            )
        hashes = set()
        for method, cpu, threads in cases:
            result = run_case(
                args.fixture.resolve(), method, cpu, threads, args.timeout
            )
            print(json.dumps(result), flush=True)
            hashes.add(result["digest"])
        if len(hashes) != 1:
            raise AssertionError("Different outputs across process or CPU modes")
