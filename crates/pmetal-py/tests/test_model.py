"""Model, Tokenizer and generation, on a tiny random checkpoint.

The checkpoint's text is gibberish; the tests check what does not depend on
quality: determinism, that every sampling argument reaches the sampler, that the
GIL is released, that Ctrl-C stops a generation, and the errors.
"""

from __future__ import annotations

import os
import signal
import threading
import time

import pmetal
import pytest
from conftest import ALPHABET, UNK, VOCAB


@pytest.fixture(scope="module")
def model(tiny_model):
    return pmetal.Model.load(tiny_model)


def test_load_reports_the_architecture_and_path(model, tiny_model):
    assert model.architecture == pmetal.ModelArchitecture.Qwen3
    assert model.path == str(tiny_model)
    assert "Qwen3" in repr(model)


def test_model_load_takes_a_path_object(tiny_model):
    assert pmetal.Model.load(tiny_model).path == str(tiny_model)


def test_greedy_generation_is_deterministic(model):
    first = model.generate("the cat", max_tokens=24, temperature=0.0)
    assert first and model.generate("the cat", max_tokens=24, temperature=0.0) == first
    # temperature 0 or less is greedy, however it is asked for.
    assert model.generate("the cat", max_tokens=24, temperature=-1.0) == first
    assert model.generate("the cat", pmetal.GenerationConfig.greedy(24)) == first


def test_a_seed_gives_the_same_text_and_another_seed_another(model):
    kwargs = {"max_tokens": 32, "temperature": 1.0, "top_k": 0, "top_p": 1.0}
    a = model.generate("the cat", seed=3, **kwargs)
    assert model.generate("the cat", seed=3, **kwargs) == a
    assert model.generate("the cat", seed=4, **kwargs) != a


def test_max_tokens_bounds_the_output(model):
    tokenizer = model.tokenizer
    for n in (1, 5, 17):
        text = model.generate("the cat", max_tokens=n, temperature=0.0)
        assert len(tokenizer.encode(text)) <= n


def test_logit_bias_steers_the_sampler(model):
    target = VOCAB["d"]
    text = model.generate("the cat", max_tokens=12, temperature=0.0, logit_bias={target: 100.0})
    assert text == "d" * len(text) and len(text) == 12
    banned = model.generate("the cat", max_tokens=40, temperature=0.0, logit_bias={VOCAB["e"]: -100.0})
    assert "e" not in banned


def test_extra_stop_tokens_end_the_generation(model):
    plain = model.generate("the cat", max_tokens=20, temperature=0.0)
    stop = model.tokenizer.encode(plain)[3]
    stopped = model.generate("the cat", max_tokens=20, temperature=0.0, stop_tokens=[stop])
    assert len(model.tokenizer.encode(stopped)) <= 3


def test_penalties_reach_the_sampler(model):
    plain = model.generate("the cat", max_tokens=24, temperature=0.0, repetition_penalty=1.0)
    penalised = model.generate("the cat", max_tokens=24, temperature=0.0, repetition_penalty=3.0)
    assert plain != penalised
    freq = model.generate("the cat", max_tokens=24, temperature=0.0, frequency_penalty=5.0)
    assert freq != plain


def test_a_config_and_keywords_combine_with_keywords_winning(model):
    config = pmetal.GenerationConfig(max_tokens=30, temperature=0.0)
    assert len(model.generate("the cat", config)) == len(model.generate("the cat", max_tokens=30, temperature=0.0))
    short = model.generate("the cat", config, max_tokens=4)
    assert len(model.tokenizer.encode(short)) <= 4


def test_generation_config_fields_and_repr():
    config = pmetal.GenerationConfig(max_tokens=9, seed=2, logit_bias={5: 1.5}, stop_tokens=[7])
    assert (config.max_tokens, config.seed, config.temperature) == (9, 2, None)
    assert config.logit_bias == {5: 1.5} and config.stop_tokens == [7]
    assert repr(config) == "GenerationConfig(max_tokens=9, seed=2, stop_tokens=[7], logit_bias=[(5, 1.5)])"
    assert pmetal.GenerationConfig.greedy().temperature == 0.0
    with pytest.raises(TypeError):
        pmetal.GenerationConfig(maxtokens=3)


def test_unset_sampling_fields_take_the_models_own_defaults(tiny_model, model):
    """The tiny model's generation_config.json says top_k=8: with it, text differs from top_k=0."""
    seeded = {"max_tokens": 40, "seed": 11, "temperature": 1.0}
    default = model.generate("the cat", **seeded)
    explicit = model.generate("the cat", top_k=8, top_p=0.95, **seeded)
    assert default == explicit
    assert default != model.generate("the cat", top_k=0, top_p=1.0, **seeded)


def test_stream_yields_the_text_generate_returns(model):
    kwargs = {"max_tokens": 40, "seed": 5, "temperature": 1.0}
    whole = model.generate("the cat", **kwargs)
    pieces = list(model.stream("the cat", **kwargs))
    assert "".join(pieces) == whole
    assert len(pieces) > 1, "text arrives in pieces"


def test_closing_a_stream_ends_the_generation_and_the_model_stays_usable(model):
    stream = model.stream("the cat", max_tokens=100_000, temperature=0.0)
    assert next(stream)
    stream.close()
    assert list(stream) == []
    assert model.generate("the cat", max_tokens=4, temperature=0.0)
    with model.stream("the cat", max_tokens=100_000, temperature=0.0) as again:
        assert next(again)
    assert model.generate("the cat", max_tokens=4, temperature=0.0)


def test_the_model_can_be_used_from_several_threads(model):
    expected = model.generate("the cat", max_tokens=16, temperature=0.0)
    results: list[str] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            results.append(model.generate("the cat", max_tokens=16, temperature=0.0))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and results == [expected] * 6


def test_the_gil_is_released_while_generating(model):
    """Another thread keeps running through a long generation."""
    ticks = 0
    stop = threading.Event()

    def tick() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        started = time.perf_counter()
        model.generate("the cat", max_tokens=3000, temperature=0.0)
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        thread.join()
    # A held GIL would leave the ticker with only the moments between calls.
    assert ticks >= elapsed * 100 * 0.2, f"{ticks} ticks in {elapsed:.2f}s"


def interrupt_after(seconds: float) -> threading.Timer:
    timer = threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    return timer


def test_ctrl_c_stops_a_generation_and_the_model_is_usable_after(model):
    timer = interrupt_after(0.3)
    started = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            model.generate("the cat", max_tokens=5_000_000, temperature=0.0)
    finally:
        timer.cancel()
    assert time.perf_counter() - started < 10
    assert model.generate("the cat", max_tokens=4, temperature=0.0)


def test_ctrl_c_stops_a_stream(model):
    timer = interrupt_after(0.3)
    try:
        with pytest.raises(KeyboardInterrupt):
            for _ in model.stream("the cat", max_tokens=5_000_000, temperature=0.0):
                pass
    finally:
        timer.cancel()
    assert model.generate("the cat", max_tokens=4, temperature=0.0)


# -- tokenizer ---------------------------------------------------------------------------------------


def test_tokenizer_round_trips_and_reports_its_special_tokens(tiny_model):
    tokenizer = pmetal.Tokenizer.from_pretrained(tiny_model)
    ids = tokenizer.encode("the cat.")
    assert tokenizer.decode(ids) == "the cat."
    assert tokenizer.vocab_size == len(VOCAB) == len(tokenizer)
    assert tokenizer.eos_token_id == VOCAB["<eos>"]
    assert tokenizer.unk_token_id == VOCAB[UNK]
    assert tokenizer.bos_token_id is None
    assert tokenizer.encode("A") == [VOCAB[UNK]], "characters outside the vocabulary are unknown"
    assert all(c in ALPHABET for c in tokenizer.decode(ids))
    assert pmetal.Tokenizer.from_file(tiny_model / "tokenizer.json").encode("the") == tokenizer.encode("the")
    assert repr(tokenizer) == f"Tokenizer(vocab_size={len(VOCAB)})"


def test_tokenizer_is_shared_between_threads(tiny_model):
    tokenizer = pmetal.Tokenizer.from_pretrained(tiny_model)
    out: list[list[int]] = []
    threads = [threading.Thread(target=lambda: out.append(tokenizer.encode("the cat"))) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(out) == 8 and all(o == out[0] for o in out)


# -- errors ------------------------------------------------------------------------------------------


def test_a_missing_model_directory_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a model directory"):
        pmetal.Model.load(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        pmetal.Tokenizer.from_pretrained(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        pmetal.Tokenizer.from_file(tmp_path / "nope.json")


def test_a_directory_without_weights_is_a_model_load_error(tmp_path, tiny_model):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text((tiny_model / "config.json").read_text())
    (broken / "tokenizer.json").write_text((tiny_model / "tokenizer.json").read_text())
    with pytest.raises(pmetal.ModelLoadError) as caught:
        pmetal.Model.load(broken)
    assert isinstance(caught.value, pmetal.PMetalError)


def test_an_unsupported_architecture_is_reported_as_such(tmp_path, tiny_model):
    odd = tmp_path / "odd"
    odd.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (odd / name).write_text((tiny_model / name).read_text())
    (odd / "config.json").write_text('{"model_type": "not-a-real-arch", "architectures": ["Nope"]}')
    with pytest.raises(pmetal.ModelLoadError):
        pmetal.Model.load(odd)


def test_an_empty_prompt_is_a_value_error(model):
    with pytest.raises(ValueError, match="no tokens"):
        model.generate("")


def test_model_close_and_context_manager(tiny_model):
    with pmetal.Model.load(tiny_model) as m:
        assert not m.closed
        assert m.generate("the cat", max_tokens=4, temperature=0.0)
    assert m.closed
    m.close()  # idempotent
    with pytest.raises(ValueError, match="closed"):
        m.generate("the cat", max_tokens=4)


def test_model_load_options_isq_kv_quant_and_prefix_cache(tiny_model):
    with pmetal.Model.load(tiny_model, kv_quant=8, prefix_cache=True) as m:
        first = m.generate("the cat", max_tokens=8, temperature=0.0)
        second = m.generate("the cat", max_tokens=8, temperature=0.0)
        assert first == second

    with pmetal.Model.load(tiny_model, kv_k_bits=8, kv_v_bits=4, kv_group_size=32) as m:
        assert m.generate("the cat", max_tokens=6, temperature=0.0)

    with pytest.raises(pmetal.ConfigError):
        pmetal.Model.load(tiny_model, kv_quant=7)
    with pytest.raises(pmetal.ConfigError):
        pmetal.Model.load(tiny_model, isq="bogus-mode")
    with pytest.raises(pmetal.ConfigError):
        pmetal.Model.load(tiny_model, fp8=True, isq="q4")


def test_model_astream_yields_same_text_as_generate(model):
    import asyncio

    kwargs = {"max_tokens": 24, "seed": 9, "temperature": 1.0}
    whole = model.generate("the cat", **kwargs)

    async def collect():
        pieces: list[str] = []
        async with model.astream("the cat", **kwargs) as stream:
            async for piece in stream:
                pieces.append(piece)
        return "".join(pieces)

    assert asyncio.run(collect()) == whole


def test_text_stream_concurrent_next_is_safe(model):
    stream = model.stream("the cat", max_tokens=32, temperature=0.0)
    pieces: list[str] = []
    lock = threading.Lock()

    def pull() -> None:
        while True:
            try:
                piece = next(stream)
            except StopIteration:
                return
            with lock:
                pieces.append(piece)

    threads = [threading.Thread(target=pull) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    expected = model.generate("the cat", max_tokens=32, temperature=0.0)
    assert "".join(pieces) == expected


def test_external_buffer_zero_copy_memoryview_and_dlpack():
    import struct

    values = [1.5, -2.25, 3.0, 4.5]
    buf = pmetal.ExternalBuffer.from_f32(values, [2, 2])
    assert buf.shape == [2, 2]
    assert buf.dtype == "f32"
    assert buf.nbytes == 16
    assert buf.__dlpack_device__() == (1, 0)

    mv = memoryview(buf)
    assert mv.readonly
    assert list(mv.shape) == [2, 2]
    assert mv.itemsize == struct.calcsize(mv.format)
    assert struct.unpack("<4f", mv.tobytes()) == tuple(values)
    assert struct.unpack("<4f", buf.to_bytes()) == tuple(values)

    capsule = buf.__dlpack__()
    assert type(capsule).__name__ == "PyCapsule"


def test_external_buffer_dlpack_round_trip_and_static_name():
    import ctypes
    import gc

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        pass

    deleter_t = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))
    DLManagedTensor._fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", deleter_t),
    ]

    api = ctypes.pythonapi
    api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetName.restype = ctypes.c_char_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
    api.PyCapsule_SetName.restype = ctypes.c_int

    values = [1.5, -2.25, 3.0, 4.5]
    buf = pmetal.ExternalBuffer.from_f32(values, [2, 2])
    capsule = buf.__dlpack__()

    # Churn heap allocations to expose any dangling capsule name pointer (CString UAF).
    _ = [f"dltensor-{i}" for i in range(2000)]
    gc.collect()
    assert api.PyCapsule_GetName(capsule) == b"dltensor"

    raw_ptr = api.PyCapsule_GetPointer(capsule, b"dltensor")
    assert raw_ptr
    managed = ctypes.cast(raw_ptr, ctypes.POINTER(DLManagedTensor)).contents
    t = managed.dl_tensor
    assert (t.device.device_type, t.device.device_id) == (1, 0)
    assert (t.dtype.code, t.dtype.bits, t.dtype.lanes) == (2, 32, 1)
    assert t.ndim == 2
    assert [t.shape[0], t.shape[1]] == [2, 2]
    assert [t.strides[0], t.strides[1]] == [2, 1]
    data_addr = (t.data or 0) + t.byte_offset
    got = list((ctypes.c_float * 4).from_address(data_addr))
    assert got == values

    # Simulate DLPack consumer taking ownership, then invoke deleter cleanly.
    assert api.PyCapsule_SetName(capsule, b"used_dltensor") == 0
    managed.deleter(ctypes.cast(raw_ptr, ctypes.POINTER(DLManagedTensor)))
    del capsule
    gc.collect()


def test_dlpack_destructor_preserves_active_exception(tmp_path):
    import ctypes
    import gc
    import shutil
    import subprocess

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler unavailable for active-exception destructor probe")

    src = tmp_path / "probe.c"
    lib_path = tmp_path / "probe.so"
    src.write_text(
        """
typedef void (*dtor_fn)(void *);
typedef void (*set_err_fn)(void *, const char *);
typedef void *(*occ_fn)(void);
typedef void (*clear_fn)(void);

int check_preserves(dtor_fn dtor, void *cap, set_err_fn set_err, occ_fn occ, clear_fn clr, void *exc) {
    set_err(exc, "active exception sentinel");
    dtor(cap);
    int preserved = (occ() == exc);
    clr();
    return preserved;
}
"""
    )
    subprocess.run([cc, "-shared", "-fPIC", "-O2", str(src), "-o", str(lib_path)], check=True)
    probe = ctypes.PyDLL(str(lib_path))
    probe.check_preserves.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    probe.check_preserves.restype = ctypes.c_int

    api = ctypes.pythonapi
    api.PyCapsule_GetDestructor.argtypes = [ctypes.py_object]
    api.PyCapsule_GetDestructor.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
    api.PyCapsule_SetName.restype = ctypes.c_int

    set_err = ctypes.cast(api.PyErr_SetString, ctypes.c_void_p)
    occ = ctypes.cast(api.PyErr_Occurred, ctypes.c_void_p)
    clr = ctypes.cast(api.PyErr_Clear, ctypes.c_void_p)
    exc_ptr = ctypes.c_void_p(id(RuntimeError))

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        pass

    deleter_t = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))
    DLManagedTensor._fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", deleter_t),
    ]

    # Case 1: consumed ("used_dltensor") capsule destroyed during active exception.
    buf = pmetal.ExternalBuffer.from_f32([1.0, 2.0], [2])
    cap = buf.__dlpack__()
    dtor_ptr = api.PyCapsule_GetDestructor(cap)
    assert dtor_ptr
    raw_ptr = api.PyCapsule_GetPointer(cap, b"dltensor")
    assert raw_ptr
    assert api.PyCapsule_SetName(cap, b"used_dltensor") == 0

    preserved = probe.check_preserves(dtor_ptr, id(cap), set_err, occ, clr, exc_ptr)
    assert preserved == 1, "destructor cleared active Python exception on consumed capsule"

    # Free the managed tensor manually since we renamed the capsule to used_dltensor.
    managed = ctypes.cast(raw_ptr, ctypes.POINTER(DLManagedTensor)).contents
    managed.deleter(ctypes.cast(raw_ptr, ctypes.POINTER(DLManagedTensor)))
    del cap

    # Case 2: unconsumed ("dltensor") capsule destroyed during active exception.
    cap2 = buf.__dlpack__()
    dtor_ptr2 = api.PyCapsule_GetDestructor(cap2)
    assert dtor_ptr2
    preserved2 = probe.check_preserves(dtor_ptr2, id(cap2), set_err, occ, clr, exc_ptr)
    assert preserved2 == 1, "destructor cleared active Python exception on unconsumed capsule"
    # Neutralize cap2 so GC does not double-free after direct destructor invocation.
    assert api.PyCapsule_SetName(cap2, b"used_dltensor") == 0
    del cap2
    gc.collect()


def test_prefix_cache_exact_repeated_prompts_match_uncached(tiny_model):
    with pmetal.Model.load(tiny_model, prefix_cache=False) as plain:
        expected_long = plain.generate("the cat", max_tokens=8, temperature=0.0)
        expected_long_16 = plain.generate("the cat", max_tokens=16, temperature=0.0)
        expected_long_4 = plain.generate("the cat", max_tokens=4, temperature=0.0)
        expected_short = plain.generate("ab", max_tokens=8, temperature=0.0)
        expected_ext = plain.generate("the dog", max_tokens=12, temperature=0.0)

    with pmetal.Model.load(tiny_model, prefix_cache=True) as cached:
        assert cached.generate("the cat", max_tokens=8, temperature=0.0) == expected_long
        # Exact repeat hits the prefix cache (leaving 1 token to prefill).
        assert cached.generate("the cat", max_tokens=8, temperature=0.0) == expected_long
        # Changing max_tokens across calls must keep the prefix cache key stable
        # (no false miss or KVCacheConfig max_seq_len mismatch).
        assert cached.generate("the cat", max_tokens=16, temperature=0.0) == expected_long_16
        assert cached.generate("the cat", max_tokens=4, temperature=0.0) == expected_long_4
        # Short 2-token exact repeat also hits cleanly.
        assert cached.generate("ab", max_tokens=8, temperature=0.0) == expected_short
        assert cached.generate("ab", max_tokens=8, temperature=0.0) == expected_short
        # Divergent prompt sharing a prefix with a different max_tokens matches uncached.
        assert cached.generate("the dog", max_tokens=12, temperature=0.0) == expected_ext
        # Request exceeding max_position_embeddings bypasses prefix cache cleanly.
        over = cached.generate("the cat", max_tokens=260, temperature=0.0)
        assert isinstance(over, str)


@pytest.mark.real_model
def test_a_real_model_generates_sensible_text():
    model = pmetal.Model.load(os.environ["PMETAL_TEST_MODEL_DIR"])
    text = model.generate("The capital of France is", max_tokens=12, temperature=0.0)
    assert "Paris" in text
