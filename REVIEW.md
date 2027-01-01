# Build and verify the PyMuPDF integration

## Aptest

Use native 64-bit CPython 3.11, Git and the C/C++ build tools for MuPDF.
For a source build of MuInfer, also install Rust and Cargo. The workflows
use `rustup toolchain install 1.100.1 --profile minimal` and set
`RUSTUP_TOOLCHAIN=1.100.1`. On Windows use a short path and Visual Studio
2022 with Desktop development with C++ and a Windows SDK. On a macOS
universal2 interpreter target the host architecture as in the workflow.

Use an Aptest checkout that supports `--muinfer` and `--muocr`. Run each
example from the parent of the checkouts in a fresh, activated virtual
environment. Aptest uses that environment for installation and testing.
The examples use PyMuPDF's default MuPDF source. To use a local MuPDF
checkout, set `PYMUPDF_SETUP_MUPDF_BUILD` to its absolute path.

Supply both inference packages for an unpublished ViGraph build. Omit
both options for PyMuPDF 2.3 and Lite. To build either dependency from
its public default branch, use `git:` in place of its checkout path.

To build and install the full wheel and run the three suites, use the
command below. For a build followed by [focused tests](#run-focused-tests-for-a-pr),
end the first command at `build` and run `python -m pip check`.

```sh
python aptest/aptest.py -p ./PyMuPDF --layout ./pymupdf_layout --4llm ./pymupdf4llm --muinfer ./MuInfer --muocr ./MuOCR --wheelhouse wheels-full --test-quick build test -t layout,4llm,p
python -m pip check
```

For Lite, start in a separate environment.

```sh
python aptest/aptest.py --plite ./PyMuPDF --wheelhouse wheels-lite --test-quick build test -t plite
python -m pip check
```

To skip Rust compilation, replace the two filenames below with matching
prebuilt wheels. Keep inputs outside the output wheelhouse. The first
location for each package supplies the wheel. The second supplies its
tests from the matching checkout.

```sh
python aptest/aptest.py -p ./PyMuPDF --layout ./pymupdf_layout --4llm ./pymupdf4llm --muinfer pip:./inputs/MUINFER_WHEEL.whl --muinfer ./MuInfer --muocr pip:./inputs/MUOCR_WHEEL.whl --muocr ./MuOCR --wheelhouse wheels-prebuilt build test -t muinfer,muocr,layout
python -m pip check
```

Without MuInfer and MuOCR checkouts, omit the second locations and use
`-t layout`, `-t 4llm` or `-t p`. Aptest skips a package's own tests when
its only location is a wheel.

The workflows use Aptest's default branch. Only the three linked PRs
select unmerged companion branches. Other PRs and manual runs use the
companions' default branches. Use the local commands above to test a
specific combination of checkouts.

## Updating a dependency

PyMuPDF's `setup.py` pins both packages for the full wheel. MuOCR declares
its own MuInfer requirement. When changing a pin, supply matching checkouts
or wheels and rerun Aptest. Aptest installs one wheel at a time. Run
`python -m pip check` in the same environment to catch conflicts in the
final installation.

## Try a document

From the Layout checkout, use the environment where Aptest installed
the full wheel.

```sh
python -c "import pymupdf4llm; print(pymupdf4llm.to_markdown('../PyMuPDF/tests/resources/small-table.pdf'))"
```

## Run focused tests for a PR

In the same Aptest environment, install the test tools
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
python -m pytest -q ../pymupdf4llm/tests/test_table_data.py ../pymupdf4llm/tests/test_table_provider_regression.py ../pymupdf4llm/tests/test_vigraph_selective.py ../pymupdf4llm/tests/test_table_html.py
```
