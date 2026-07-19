"""Dataset decoding helpers (no network: blobs are built locally)."""
from __future__ import annotations

import base64
import json
import os
import pickle
import zlib

import pytest

from open_fugu.data.loaders import _lcb_test_cases

_CASES = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]


def _blob(obj) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()


def test_lcb_public_json_cases():
    assert _lcb_test_cases(json.dumps(_CASES)) == _CASES
    assert _lcb_test_cases("") == []


def test_lcb_private_pickled_json_string():
    # The real private-case format: pickle(json string) -> zlib -> base64.
    assert _lcb_test_cases(_blob(json.dumps(_CASES))) == _CASES


class _Exploit:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_lcb_private_pickle_refuses_globals():
    with pytest.raises(pickle.UnpicklingError):
        _lcb_test_cases(_blob(_Exploit()))
