import difflib
import glob
import os
from pathlib import Path
import sys
import textwrap
import time

import pipcl

import pymupdf
import pymupdf.features
import pymupdf.layout


g_root = os.path.abspath(f'{__file__}/../..')

def test_simple():
    l = pymupdf.features.features_test('foo')
    assert l == 3

def test_activate():
    pymupdf.layout.activate()

def test_features():
    print()
    rect = pymupdf.mupdf.FzRect(pymupdf.mupdf.FzRect.Fixed_INFINITE)
    stext_page = pymupdf.mupdf.FzStextPage(rect)    # mediabox
    region = pymupdf.mupdf.FzRect(0, 0, 100, 100)
    features = pymupdf.features.fz_features_for_region(stext_page, region, 0)
    print(f'{features=}:')
    for name in dir(features):
        if not name.startswith('_') and name != 'this':
            print(f'    {name}: {getattr(features, name)!r}')


def print_unicode_safe(text, indent='', errors='backslashreplace'):
    '''
    Like print() but allows indentation and control of encoding
    errors.

    Useful on Windows to avoid exceptions if we attempt to print
    unicode characters that cannot be represented in Windows'
    non-utf8 encoding.
    '''
    if indent:
        text = textwrap.indent(text, indent)
    if not text.endswith('\n'):
        text += '\n'
    text_b = text.encode(sys.stdout.encoding, errors=errors)
    sys.stdout.flush()
    sys.stdout.buffer.write(text_b)


def test_competitor_examples():
    '''
    Check output for documents in repository CompetitorExamples.

    Our behaviour depends on environment variable
    PYMUPDF_LAYOUT_test_competitor_examples_dir:

    * If unset: we git clone
      git@github.com:pymupdf/CompetitorExamples.git. This will fail if we do
      not have appropriate credentials.

    * If empty string, we do nothing.

    * Otherwise it is assumed to be a local checkout.
    '''
    print(f'test_competitor_examples(): currently disabled.')
    return

    import pymupdf4llm

    PYMUPDF_LAYOUT_test_competitor_examples_dir = os.environ.get('PYMUPDF_LAYOUT_test_competitor_examples_dir')
    AUDITWHEEL_PLAT = os.environ.get('AUDITWHEEL_PLAT')
    if PYMUPDF_LAYOUT_test_competitor_examples_dir == '':
        print(f'test_competitor_examples(): not running because {PYMUPDF_LAYOUT_test_competitor_examples_dir=}.')
        return
    elif AUDITWHEEL_PLAT and AUDITWHEEL_PLAT.startswith('manylinux_'):
        # manylinux does not have ssh.
        print(f'test_competitor_examples(): not running because {AUDITWHEEL_PLAT=}.')
        return
    elif PYMUPDF_LAYOUT_test_competitor_examples_dir is None:
        ced = pipcl.git_get(
                'git-competitor_examples',
                remote='git@github.com:pymupdf/CompetitorExamples.git',
                branch='main',
                )
    else:
        ced = PYMUPDF_LAYOUT_test_competitor_examples_dir
    print()
    ced_abs = os.path.abspath(ced)
    pattern = f'{ced_abs}/_docs/*'
    print(f'{ced=}.')
    print(f'{ced_abs=}.')
    print(f'{pattern=}.')
    paths = list(sorted(glob.glob(pattern)))
    assert paths, f'No paths found in {pattern=}.'
    for path in paths:
        print(f'test_competitor_examples(): processing {path=}.', flush=1)
        with pymupdf.open(path) as document:
            expected_path = f'{g_root}/tests/competitor_examples_{os.path.basename(path)}.md'
            try:
                with open(expected_path) as f:
                    md_expected = f.read()
            except Exception:
                print(f'Cannot read {expected_path}.')
                md_expected = None
            t0 = time.time()
            md = pymupdf4llm.to_markdown(document, table_strategy='lines')
            t = time.time() - t0
            print(f'test_competitor_examples(): {t=}', flush=1)
            if md_expected:
                print(f'md_expected:')
                print_unicode_safe(md_expected, indent='    ')
            print(f'md:')
            print_unicode_safe(md, indent='    ')
            if md_expected:
                if md != md_expected:
                    lines = difflib.unified_diff(
                            md_expected.split('\n'),
                            md.split('\n'),
                            fromfile='md_expected',
                            tofile='md',
                            lineterm='',
                            )
                    print_unicode_safe('\n'.join(lines), indent='    ')

                assert md == md_expected
            else:
                # We need to specify utf8 on Windows, otherwise default
                # encoding can fail to handle some characters.
                with open(expected_path, 'w', errors='backslashreplace') as f:
                    f.write(md)
                print(f'test_competitor_examples(): have written to {expected_path=}.')


def test_activate_output():
    import pymupdf4llm

    pdf_path = os.path.join(g_root, 'tests', 'test_activate.pdf')
    with pymupdf.open(pdf_path) as doc:
        implicit = pymupdf4llm.to_markdown(doc, use_ocr=False)
    pymupdf.layout.activate()
    with pymupdf.open(pdf_path) as doc:
        explicit = pymupdf4llm.to_markdown(doc, use_ocr=False)
    assert explicit == implicit

    version = pymupdf.layout.get_runtime().version
    expected = Path(__file__).with_name(f"test_activate_{version}.md")
    # Ignore trailing spaces in the checked-in fixture, preserve line breaks.
    assert [line.rstrip() for line in explicit.rstrip().splitlines()] == expected.read_text(
        encoding="utf-8"
    ).splitlines()


def test_show_build_info():
    print()
    print(f'Not doing anything because there is no longer a real pymupdf_layout package.')
    return

    # 2026-10-05: Preserving this old code for now, just in case we ever need
    # to use a separate pymupdf_layout package.
    #
    # Get pymupdf.layout version with importlib because it is only present in
    # >=1.26.7.
    import importlib
    layout_version = importlib.metadata.version('pymupdf.layout')

    print(f'{layout_version=}')
    layout_version_tuple = pipcl.version_to_tuple(layout_version)
    print(f'{layout_version_tuple=}')
    if layout_version_tuple >= (1, 26, 7):
        # Everything should be present.
        print(f'{pymupdf.layout.git_sha=}')
        print(f'{pymupdf.layout.platform_python_implementation=}')
        print(f'{pymupdf.layout.version=}')
        print(f'{pymupdf.layout.version_tuple=}')
    else:
        # Don't fail if fields are not present.
        print(f'{getattr(pymupdf.layout, "git_sha")=}')
        print(f'{getattr(pymupdf.layout, "platform_python_implementation")=}')
        print(f'{getattr(pymupdf.layout, "version")=}')
        print(f'{getattr(pymupdf.layout, "version_tuple")=}')


def test_92():
    try:
        import pymupdf4llm
    except ImportError:
        print(f'test_92(): doing nothing because pymupdf4llm not installed.')
        return
    import pymupdf4llm
    path = os.path.normpath(f'{__file__}/../../tests/test_92.pdf')
    with pymupdf.open(path) as document:
        e = None
        try:
            md = pymupdf4llm.to_markdown(document)
        except Exception as ee:
            e = ee
        print()
        print(f'pymupdf4llm.to_markdown() returned {e=}.')
        if pymupdf4llm.version_tuple < (0, 2, 6):
            assert e, f'Did not get expected exception, {pymupdf4llm.version_tuple=}.'
        else:
            assert not e, f'Unexpected exception from pymupdf4llm.to_markdown(), {pymupdf4llm.version_tuple=}: {e}'
