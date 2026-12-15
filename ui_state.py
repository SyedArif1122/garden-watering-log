"""Keep widget values when their tab is not drawn.

Mizan v4 only runs the tab you are looking at (lazy tabs), which is what makes it fast. Streamlit
forgets the value of a widget that isn't drawn during a run, so without this module every setting in
a tab you left (Scanner list, chart zoom, radar filters...) would reset when you came back.

`keep_widget_state()` runs at the top of every script run:
    1. puts back any saved value whose widget was not drawn last run (so it is missing now);
    2. saves the current value of every keyed widget whose value can safely be written back
       (numbers, text, toggles, selections). Buttons, file uploaders, forms and data editors are
       never saved: Streamlit doesn't allow writing those, and a button must not "click itself".

It reads Streamlit internals inside try/except. If a future Streamlit release changes them, the only
effect is that tab settings reset when you switch tabs; nothing breaks.
"""
from __future__ import annotations

import datetime as _dt

import streamlit as st

_SAFE_TYPES = {"bool_value", "double_value", "int_value", "string_value", "double_array_value",
               "int_array_value", "string_array_value"}
_STORE = "_mz_kept_widgets"


def _plain(v) -> bool:
    if v is None or isinstance(v, (bool, int, float, str, _dt.date, _dt.time, _dt.datetime)):
        return True
    if isinstance(v, (list, tuple)):
        return all(_plain(x) for x in v)
    return False


def keep_widget_state() -> None:
    ss = st.session_state
    if _STORE not in ss:
        ss[_STORE] = {}
    saved: dict = ss[_STORE]
    for k, v in list(saved.items()):
        if k not in ss:
            try:
                ss[k] = v
            except Exception:
                saved.pop(k, None)
    try:
        from streamlit.runtime.state.session_state_proxy import get_session_state
        state = get_session_state()._state
        meta = state._new_widget_state.widget_metadata
        for k, wid in list(state._key_id_mapper._key_id_mapping.items()):
            if k.startswith("$$") or k == _STORE:
                continue
            m = meta.get(wid)
            if m is None or getattr(m, "value_type", None) not in _SAFE_TYPES:
                continue
            if k in ss:
                v = ss[k]
                if _plain(v):
                    saved[k] = v
    except Exception:
        pass
