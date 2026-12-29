# Review the PyMuPDF 2.4 integration locally

Use this workflow to test the three PRs together before their wheels are
published. The full PyMuPDF wheel contains both Layout and PyMuPDF4LLM.
Their two small companion wheels carry upgrade metadata. MuRuntime and
MuOCR each ship separately.

## Prepare the checkouts

Check out the PR heads of [PyMuPDF](https://github.com/pymupdf/PyMuPDF),
[Layout](https://github.com/ArtifexSoftware/pymupdf_layout) and
[PyMuPDF4LLM](https://github.com/pymupdf/pymupdf4llm) in clean Git working
trees. Keep these directories together, or pass absolute paths with
`--core` and `--llm`.
Use the PR revisions, including the Layout checkout containing this guide.
The command builds temporary copies of committed files and leaves the
three checkouts untouched.

```text
review/
    PyMuPDF/
    pymupdf_layout/
    pymupdf4llm/
```

Use native 64-bit CPython 3.11 with `venv` and `ensurepip`, Git, Rust with
Cargo, and the C/C++ tools required to build MuPDF. Use a recent 3.11
patch release with tarfile extraction filters. On Windows use a short
working path and Visual Studio 2022 with Desktop development with C++
and a Windows SDK. On Linux install a C/C++ compiler, make and Python
development headers. Allow space for the MuPDF source and build tree.
The review uses the host platform's wheel tags.

## Build and verify

From the parent directory run the following commands.

```sh
cd pymupdf_layout
python -m wheel_tools.review
```

The first run needs access to GitHub, the MuPDF download site and the
Python package index. It downloads the [MuPDF 1.28.7 source archive](https://mupdf.com/downloads/archive/mupdf-1.28.7-source.tar.gz)
and checks its SHA-256. It installs the [build requirements](wheel_tools/release-requirements.txt)
in a temporary environment, builds [MuRuntime](https://github.com/ArtifexSoftware/MuRuntime/commit/2efc73d82ffbf48bca88c095720c20c2dd07b0dd)
and tests [MuOCR](https://github.com/ArtifexSoftware/MuOCR/commit/792b75a946d36b90fd589cd23ee73deae7cad7de)
with that exact runtime wheel. The PyMuPDF build uses those same two wheels.
No private model inputs, previous PyMuPDF installation or release service
are needed.

The verifier checks wheel contents, model hashes and dependencies, then
installs only the full PyMuPDF wheel by path into a fresh environment.
Pip resolves the companion wheels offline. The checks cover ViGraph 0.2.3
and 0.2.4 table recognition on PyMuPDF's `tests/resources/small-table.pdf`,
Markdown and HTML output, built-in and custom OCR on generated scans, batch
conversion, CPU dispatch and Linux fork behavior. The default path must work
without ONNX Runtime, OpenCV or a separate ViGraph package.

A successful run prints the three source revisions and the verified wheel
path. The default output is a new sibling directory `../review-wheels`.
It contains five wheels, the build report and the Python wheels in `deps/`.
Choose another new directory with `--out DIR` for a later build.

## Try a document

Create a new CPython 3.11 virtual environment, activate it and run these
commands from the Layout checkout.

```sh
python -m pip install --no-index --find-links ../review-wheels --find-links ../review-wheels/deps pymupdf==2.4
python -m pip check
python -c "import pymupdf4llm; print(pymupdf4llm.to_markdown('../PyMuPDF/tests/resources/small-table.pdf'))"
```

## Run focused tests for a PR

These optional checks use the installation above. Install the test tools
with `python -m pip install pytest pandas`. Set `PYMUPDF_SYSINSTALL_ROOT`
to `-` in your test shell so the PyMuPDF and 4LLM test suites use this
environment without installing other packages. In PowerShell use
`$env:PYMUPDF_SYSINSTALL_ROOT = "-"`. In a POSIX shell use
`export PYMUPDF_SYSINSTALL_ROOT=-`.

Run each suite separately from the Layout directory. The commands cover
Layout inference and projection, PyMuPDF table cells and redaction, and
4LLM table rendering and selective OCR, respectively.

```sh
python -m pytest -q tests/test_model_resources.py tests/test_distribution.py tests/test_vigraph_postprocess.py tests/test_table_projection.py
python -m pytest -q ../PyMuPDF/tests/test_table_data.py ../PyMuPDF/tests/test_layout_tables.py ../PyMuPDF/tests/test_redaction_snapshot.py
python -m pytest -q ../pymupdf4llm/tests/test_table_data.py ../pymupdf4llm/tests/test_table_provider_regression.py ../pymupdf4llm/tests/test_vigraph_selective.py
```

## Reuse local inputs

Use `--archive PATH` for an existing copy of the pinned MuPDF source archive.
To skip Rust compilation, supply a trusted directory containing one matching
MuRuntime wheel and one MuOCR wheel, each with the `.whl.sha256` file created
by its repository's `verify.py`. Build MuOCR with `--runtime-wheel` pointing
at that MuRuntime wheel. The checksum files detect accidental changes.
Only use inputs from a trusted build.

For a fully offline build, prepare the Python wheels on a connected machine
with the same Python and platform. Transfer them with the two verified
companion wheels, their checksums and the MuPDF archive.

```sh
python -m pip download --only-binary=:all: -r wheel_tools/release-requirements.txt -d ../deps
python -m wheel_tools.review --archive ../mupdf-1.28.7-source.tar.gz --wheels ../companions --find-links ../deps --out ../offline-review
```
