"""A stand-in for the `streamlit` module so every page can be executed in tests.

It does not render anything. It records each call and returns sensible
defaults (first option of a selectbox, the default of an input, False for
buttons unless told otherwise), which is enough to run each page script top to
bottom and catch runtime errors (bad column names, wrong types, failing queries).
"""
from __future__ import annotations

import types


class StopPage(Exception):
    pass


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


class _API:
    def __init__(self, root=None):
        self._root = root or self

    # context manager support (columns, tabs, expander, sidebar, chat_message ...)
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def _rec(self, name, *a, **k):
        self._root.calls.append((name, a, k))

    # ---- inputs
    def selectbox(self, label, options, index=0, format_func=str, key=None, **k):
        options = list(options)
        self._rec("selectbox", label)
        if key and key in self._root.overrides:
            return self._root.overrides[key]
        if options:
            format_func(options[index or 0])
            return options[index or 0]
        return None

    def multiselect(self, label, options, default=None, key=None, **k):
        self._rec("multiselect", label)
        if key and key in self._root.overrides:
            return self._root.overrides[key]
        return list(default or [])

    def radio(self, label, options, index=0, key=None, **k):
        self._rec("radio", label)
        if key and key in self._root.overrides:
            return self._root.overrides[key]
        return list(options)[index]

    def text_input(self, label, value="", key=None, **k):
        self._rec("text_input", label)
        return self._root.overrides.get(key, value)

    def text_area(self, label, value="", key=None, **k):
        self._rec("text_area", label)
        return value

    def date_input(self, label, value=None, key=None, **k):
        self._rec("date_input", label)
        return self._root.overrides.get(key, value)

    def slider(self, label, min_value=None, max_value=None, value=None, key=None, **k):
        return self._root.overrides.get(key, value)

    def number_input(self, label, value=0, key=None, **k):
        return self._root.overrides.get(key, value)

    def toggle(self, label, value=False, key=None, **k):
        return self._root.overrides.get(key, value)

    checkbox = toggle

    def button(self, label, key=None, **k):
        self._rec("button", label)
        return key in self._root.pressed or label in self._root.pressed

    def download_button(self, label, data=None, *a, **k):
        self._rec("download_button", label)
        assert data is not None
        return False

    def chat_input(self, placeholder="", **k):
        return self._root.chat

    # ---- layout
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_API(self._root) for _ in range(n)]

    def tabs(self, labels):
        return [_API(self._root) for _ in labels]

    def expander(self, label, expanded=False, **k):
        return _API(self._root)

    def container(self, **k):
        return _API(self._root)

    def chat_message(self, role, **k):
        return _API(self._root)

    def spinner(self, text="", **k):
        return _API(self._root)

    def empty(self):
        return _API(self._root)

    def form(self, key, **k):
        return _API(self._root)

    def stop(self):
        raise StopPage()

    # ---- output (all recorded)
    def metric(self, label, value, delta=None, **k):
        self._rec("metric", label, value)

    def dataframe(self, data=None, **k):
        self._rec("dataframe", getattr(data, "shape", None))

    def plotly_chart(self, fig, **k):
        self._rec("plotly_chart")

    def bar_chart(self, data=None, **k):
        self._rec("bar_chart", getattr(data, "shape", None))

    def line_chart(self, data=None, **k):
        self._rec("line_chart", getattr(data, "shape", None))

    def scatter_chart(self, data=None, **k):
        self._rec("scatter_chart", getattr(data, "shape", None))

    def __getattr__(self, name):
        # any other st.xxx(...) output call: record and return None
        if name.startswith("__"):
            raise AttributeError(name)

        def f(*a, **k):
            self._rec(name, *a[:1])
            return None
        return f


class FakeStreamlit(types.ModuleType):
    def __init__(self, overrides=None, pressed=(), chat=None):
        super().__init__("streamlit")
        self.calls = []
        self.overrides = dict(overrides or {})
        self.pressed = set(pressed)
        self.chat = chat
        self.session_state = SessionState()
        self._api = _API(self)
        self._api.calls = self.calls
        self._api.overrides = self.overrides
        self._api.pressed = self.pressed
        self._api.chat = chat
        self.sidebar = _API(self._api)
        self._api.calls = self.calls

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._api, name)

    # decorators
    @staticmethod
    def cache_data(func=None, **k):
        if func is None:
            return lambda f: f
        return func

    cache_resource = cache_data
