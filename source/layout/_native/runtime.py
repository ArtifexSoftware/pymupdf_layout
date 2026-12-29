"""Worker-local ViGraph runtime. No file I/O or model construction per page."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
import os
from threading import RLock, Lock
from typing import Callable

import numpy as np

from ..inference.hooks import HookRegistry
from ..common_util import layout_threads
from .local_correction import Correction
from .models import Deployment, OCR_FILES, PACK_ONLY, ROLES

DEFAULT_VERSION = "0.2.4"


def _default_backend():
    if PACK_ONLY:
        return "c"
    from ._research import default_backend

    return default_backend()


@dataclass(frozen=True)
class Stage:
    """A trusted callable receiving a HookContext."""

    event: str
    run: Callable
    priority: int = 0

    def register(self, model):
        if not callable(self.run) or not isinstance(self.priority, int):
            raise TypeError("Expected a stage callable and integer priority")
        if self.event != "post_stage1":
            model.hook(self.event, self.run, priority=self.priority)
            return

        def between(ctx):
            # OCR 'auto' can have already computed this page's CNN outputs.
            stage1 = ctx.model._ensure_stage1(ctx.data)
            shapes = {k: v.shape for k, v in stage1.items()}
            self.run(ctx)
            outputs = ctx.data["stage1"]
            if (
                not isinstance(outputs, dict)
                or outputs.keys() != shapes.keys()
                or any(
                    not isinstance(outputs[k], np.ndarray)
                    or outputs[k].shape != shape
                    or outputs[k].dtype != np.float32
                    or not np.isfinite(outputs[k]).all()
                    for k, shape in shapes.items()
                )
            ):
                raise ValueError("Invalid post_stage1 outputs")

        model.hook("pre_model", between, priority=self.priority)


@dataclass(frozen=True)
class OCR:
    # BGR uint8 image -> line boxes in pixels, text strings in the same order.
    recognize: Callable | None = None
    mode: str = "auto"

    def __post_init__(self):
        if (
            self.recognize is not None and not callable(self.recognize)
        ) or self.mode not in ("auto", "always"):
            raise ValueError("Expected OCR callback and auto/always mode")

    def prepare(self, ctx):
        ctx.ocr_func = self.recognize
        ctx.use_ocr = self.mode


@dataclass(frozen=True)
class Route:
    ocr: OCR | None = None
    stages: tuple[Stage, ...] = ()
    correction: Correction | None = None

    def bind(self, template):
        # Sessions share caches across tenants within one serial worker. Mutable
        # table state, feature callbacks and registries never cross routes.
        model = copy(template)
        model.table_model = copy(template.table_model)
        model._hooks = HookRegistry()
        if self.ocr is not None:
            model.hook("pre_create_data", self.ocr.prepare, priority=-1000)
        if self.correction is not None:
            hook = self.correction.bind(model)
            model.hook("post_model", model._logits_hook_adapter(hook), priority=-1000)
        for step in self.stages:
            step.register(model)
        return model


class Runtime:
    """One worker. Publish only fully loaded snapshots, pin one per request."""

    @classmethod
    def from_environment(cls):
        version = os.environ.get("PYMUPDF_LAYOUT_VERSION", DEFAULT_VERSION).strip()
        backend = (
            os.environ.get("PYMUPDF_LAYOUT_BACKEND", _default_backend()).strip().lower()
        )
        overrides = {}
        for role in (*ROLES, *OCR_FILES):
            key = f"PYMUPDF_LAYOUT_BACKEND_{role.upper()}"
            if key in os.environ:
                overrides[role] = os.environ[key].strip().lower()
        return cls(
            layout_threads(), version=version, backend=backend, backends=overrides
        )

    def __init__(
        self,
        threads=1,
        *,
        version=DEFAULT_VERSION,
        backend=None,
        backends=None,
        pack=None,
    ):
        if not 0 <= threads <= 1024:
            raise ValueError("Expected 0 to 1024 threads")
        self._threads = threads
        self._writer = Lock()
        self._state = Lock()
        self._serial = RLock()
        self._routes = {None: (Route(), None)}
        self._backend = _default_backend() if backend is None else backend
        self._publish(Deployment(version, threads, self._backend, backends, pack))

    @property
    def pack(self):
        with self._state:
            return (
                self._deployment.pack
                or self._deployment.small_pack
                or self._deployment.sgc_pack
            )

    @property
    def version(self):
        with self._state:
            return self._deployment.version

    @property
    def backends(self):
        with self._state:
            return self._deployment.backends

    @property
    def base_sha256(self):
        with self._state:
            return self._deployment.template.base_sha256

    def _publish(self, candidate):
        # Writers are serialized. Bind all correction models and hooks before
        # exposing any new session to readers.
        updated = {
            key: (route, route.bind(candidate.template))
            for key, (route, _) in self._routes.items()
        }
        with self._state:
            self._deployment, self._routes = candidate, updated

    def select(self, version, *, backend=None, backends=None, models=None):
        """Retain the engine across version switches unless explicitly replaced."""
        with self._writer:
            if backend is None:
                backend = "ort" if models else self._backend
            self._publish(
                Deployment(version, self._threads, backend, backends, models=models)
            )
            self._backend = backend

    def reload_onnx(self, models):
        """Replace ONNX models in research builds. Release builds support only MuPack reloads."""
        if PACK_ONLY:
            raise ValueError("This ViGraph distribution supports only MuPack reloads")
        from ._research import replace_onnx

        with self._writer:
            self._publish(replace_onnx(self._deployment, self._threads, models))

    def reload(self, path, *, sha256, small=False, sgc=False):
        """Set small=True for 0.2.4 Stage 1 or sgc=True for Stage 2."""
        if not sha256:
            raise ValueError("Expected the approved SHA-256 for this deployment")
        with self._writer:
            cur = self._deployment
            if not (cur.pack or cur.small_pack or cur.sgc_pack):
                raise ValueError("No MuPack model selected")
            if small and sgc:
                raise ValueError("Replace one pack at a time")
            if sgc and cur.sgc_pack is None:
                raise ValueError("SGC pack requires native 0.2.4 Stage 2")
            if small and cur.small_pack is None:
                raise ValueError("Small pack requires native 0.2.4 Stage 1")
            from . import native

            if cur.pack is None and not (small or sgc):
                small = cur.small_pack is not None
                sgc = not small
            pack = native.load_pack(path, sha256=sha256, small=small, sgc=sgc)
            self._publish(
                Deployment(
                    cur.version,
                    self._threads,
                    "c" if PACK_ONLY else "ort",
                    cur.backends,
                    cur.pack if small or sgc else pack,
                    cur.models,
                    pack if small else cur.small_pack,
                    pack if sgc else cur.sgc_pack,
                )
            )

    def configure(self, customer, **changes):
        """Update only supplied fields. Pass correction=None to detach a ZIP."""
        if not isinstance(customer, str) or not customer.strip():
            raise ValueError("Expected a customer ID")
        if "stages" in changes:
            changes["stages"] = tuple(changes["stages"])
        with self._writer:
            old = self._routes.get(customer, self._routes[None])[0]
            route = replace(old, **changes)
            model = route.bind(self._deployment.template)
            with self._state:
                self._routes[customer] = (route, model)

    def remove(self, customer):
        if customer is None:
            raise ValueError("Cannot remove the base route")
        with self._writer, self._state:
            del self._routes[customer]

    @contextmanager
    def request(self, customer=None):
        # A missing customer must not silently use somebody else's settings.
        with self._state:
            _, model = self._routes[customer]
        with self._serial:
            yield model

    def predict(self, page, *, customer=None, **options):
        if {"data_dict", "logits_hook", "ocr_func", "use_ocr"} & options.keys():
            raise ValueError(
                "Configure OCR and hooks on the route. Use request() for prepared data."
            )
        with self.request(customer) as model:
            return model.predict(page, **options)
