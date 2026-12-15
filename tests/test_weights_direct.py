"""CPU tests of the direct-I/O (O_DIRECT) Phi-4 weight verifier on tiny synthetic fixtures.

No weight shard, data store, .env or GPU is touched: every "shard" is a few KiB of random bytes in the
pytest tmp_path. O_DIRECT support is probed on that filesystem; the tests skip (with the reason) only if
the kernel refuses an O_DIRECT open/read there. Synthetic fixtures test mechanics only.
"""
import ctypes
import errno
import fcntl
import hashlib
import json
import mmap
import os
import pathlib
import random
import tracemalloc

import pytest

from crypto_predictor import weights_direct as W

NAMES = ['config.json', 'model.safetensors.index.json'] + [f'model-{i:05d}-of-00006.safetensors' for i in range(1, 7)]
# Sizes cover empty, sub-block, exact block, block+1, exact buffer multiple, buffer+tail and a multi-chunk file.
SIZES = [0, 1, 4095, 4096, 4097, 8192, 8192 + 123, 5 * 8192 + 4096 + 17]
SMALL = 8192                                         # small aligned buffer to force multi-chunk reads
MARKER = b'CONTENT-MARKER-never-logged-'
SECRET = 'sentinel-secret-value-9f3e'


def _o_direct_supported(directory):
    probe = directory / '.o_direct_probe'
    probe.write_bytes(b'x' * 5000)
    buffer = mmap.mmap(-1, 8192)
    try:
        fd = os.open(probe, os.O_RDONLY | os.O_DIRECT)
        try:
            with memoryview(buffer) as view:
                return os.preadv(fd, [view], 0) == 5000, None
        finally:
            os.close(fd)
    except (OSError, AttributeError) as error:
        return False, '%s errno=%s' % (type(error).__name__, getattr(error, 'errno', None))
    finally:
        buffer.close(); probe.unlink()


@pytest.fixture
def weights(tmp_path):
    supported, reason = _o_direct_supported(tmp_path)
    if not supported:
        pytest.skip('O_DIRECT open/read refused by the filesystem of %s: %s' % (tmp_path, reason))
    root = tmp_path / 'phi4'
    root.mkdir()
    rng = random.Random(7)
    files = []
    for name, size in zip(NAMES, SIZES):
        data = (MARKER + bytes(rng.getrandbits(8) for _ in range(max(0, size - len(MARKER)))))[:size]
        (root / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        files.append(dict(name=name, bytes=size, sha256=digest, official_lfs_sha256=digest if name.endswith('.safetensors') else None))
    write_manifest(root, files)
    prior = tmp_path / 'prior.json'
    prior.write_text('{"prior": true}\n')
    return root, prior, files


def write_manifest(root, files, **overrides):
    manifest = dict(repo='microsoft/phi-4', revision=W.REVISION, files=files)
    manifest.update(overrides)
    (root / 'download-manifest.json').write_text(json.dumps(manifest))


def old_verifier():
    from scripts import highres_probe
    return highres_probe.verify_official_weights


def outcome(call, *args, **kwargs):
    try:
        return 'ok', call(*args, **kwargs)
    except Exception as error:                       # noqa: BLE001 - compared below
        return 'error', error


DIAG_KEYS = {'name', 'manifest_index', 'realpath', 'stage', 'failed', 'io_mode', 'io_note', 'alignment',
             'buffer_bytes', 'expected', 'actual_size', 'actual_digest', 'bytes_read', 'eof_seen', 'read_error',
             'read_calls', 'short_reads', 'overlap_reread_bytes', 'interrupted_reads', 'shrank_during_read',
             'o_direct_in_flags', 'fd_before', 'fd_after', 'path_before', 'path_after', 'seconds'}


def open_fds():
    return len(os.listdir('/proc/self/fd'))


# ---------------------------------------------------------------- constants and success path

def test_constants_match_the_reviewed_buffered_verifier_and_preflight():
    from scripts import highres_probe
    from crypto_predictor import pair_preflight as P
    assert W.REVISION == highres_probe.REVISION == P.REVISION
    assert W.EXPECTED_NAMES == set(NAMES) and len(W.EXPECTED_NAMES) == 8
    assert W.BUFFER_BYTES == 4 * 1024 * 1024 and W.BUFFER_BYTES % W.ALIGNMENT == 0 and W.BUFFER_BYTES % mmap.PAGESIZE == 0
    assert W.POLICY == 'full current SHA256 verification; reviewed load_phi4 checks'


@pytest.mark.parametrize('buffer_bytes', [SMALL, W.BUFFER_BYTES])
def test_success_hashes_exact_bytes_and_reports_direct_io(weights, buffer_bytes):
    root, prior, files = weights
    before = open_fds()
    result = W.verify_official_weights_direct(root, prior, buffer_bytes=buffer_bytes)
    assert open_fds() == before
    old = old_verifier()(root, prior)
    assert {k: result[k] for k in old} == old                     # same keys and values as the buffered verifier
    assert result['io_mode'] == 'direct_O_DIRECT' and result['buffered_fallback'] is False and result['retries'] == 0
    assert 'no proof that the page cache was bypassed' in result['io_note']
    assert result['prior_evidence_sha256'] == hashlib.sha256(prior.read_bytes()).hexdigest()
    assert [c['name'] for c in result['file_checks']] == NAMES
    for check, entry in zip(result['file_checks'], files):
        assert check['bytes_read'] == check['size'] == entry['bytes'] and check['digest_ok'] and check['eof_seen']
        assert check['o_direct_in_flags'] is True and check['metadata_unchanged'] and check['read_consistent']
    json.dumps(result, allow_nan=False)


def test_every_request_is_aligned_into_one_reused_page_aligned_buffer(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    requests = []
    def spy(fd, buffers, offset, *rest):
        view, = buffers
        holder = ctypes.c_char.from_buffer(view); address = ctypes.addressof(holder); del holder
        requests.append((offset, len(view), address, bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT)))
        return real(fd, buffers, offset, *rest)
    monkeypatch.setattr(os, 'preadv', spy)
    W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert requests and all(o % W.ALIGNMENT == 0 and n == SMALL for o, n, _, _ in requests)
    assert len({a for _, _, a, _ in requests}) == 1 and requests[0][2] % mmap.PAGESIZE == 0
    assert all(direct for *_, direct in requests)


def test_no_buffered_read_of_any_weight_file(weights, monkeypatch):
    root, prior, _ = weights
    opened = []
    real_open = pathlib.Path.open
    def spy(self, *args, **kwargs):
        opened.append(self.name)
        return real_open(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, 'open', spy)
    import io, builtins
    real_io = io.open
    def io_spy(file, *args, **kwargs):
        opened.append(os.path.basename(str(file)))
        return real_io(file, *args, **kwargs)
    monkeypatch.setattr(io, 'open', io_spy); monkeypatch.setattr(builtins, 'open', io_spy)
    W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert not set(opened) & set(NAMES)


def test_python_allocations_stay_bounded(weights, tmp_path):
    root, prior, files = weights
    big = os.urandom(3 * 1024 * 1024 + 11)
    name = NAMES[-1]
    (root / name).write_bytes(big)
    files[-1] = dict(files[-1], bytes=len(big), sha256=hashlib.sha256(big).hexdigest(),
                     official_lfs_sha256=hashlib.sha256(big).hexdigest())
    write_manifest(root, files)
    tracemalloc.start()
    try:
        W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024                                   # the file is never held in Python memory


# ---------------------------------------------------------------- same decisions as the buffered verifier

def mutate(rng, root, files):
    files = json.loads(json.dumps(files))
    overrides = {}
    kind = rng.choice(['none', 'bytes', 'bytes_missing', 'bytes_str', 'sha', 'sha_missing', 'official', 'official_empty',
                       'official_none', 'official_zero', 'truncate', 'append', 'flip', 'revision', 'repo', 'extra',
                       'missing_entry', 'reverse'])
    entry = rng.choice(files)
    if kind == 'bytes':
        entry['bytes'] += rng.choice([-1, 1])
    elif kind == 'bytes_missing':
        entry.pop('bytes')
    elif kind == 'bytes_str':
        entry['bytes'] = str(entry['bytes'])
    elif kind == 'sha':
        entry['sha256'] = '0' * 64
    elif kind == 'sha_missing':
        entry.pop('sha256')
    elif kind == 'official':
        entry['official_lfs_sha256'] = 'f' * 64
    elif kind in ('official_empty', 'official_none', 'official_zero'):
        entry['official_lfs_sha256'] = {'official_empty': '', 'official_none': None, 'official_zero': 0}[kind]
    elif kind in ('truncate', 'append', 'flip'):
        path = root / entry['name']
        data = bytearray(path.read_bytes())
        if kind == 'truncate' and data:
            data = data[:-1]
        elif kind == 'append':
            data += b'\0'
        elif data:
            data[len(data) // 2] ^= 1
        path.write_bytes(bytes(data))
    elif kind == 'revision':
        overrides['revision'] = '0' * 40
    elif kind == 'repo':
        overrides['repo'] = 'someone/phi-4'
    elif kind == 'extra':
        files.append(dict(name='extra.bin', bytes=0, sha256=hashlib.sha256(b'').hexdigest()))
    elif kind == 'missing_entry':
        files.remove(entry)
    elif kind == 'reverse':
        files.reverse()
    write_manifest(root, files, **overrides)
    return kind


def test_randomized_decisions_and_exceptions_equal_the_buffered_verifier(weights):
    root, prior, files = weights
    originals = {n: (root / n).read_bytes() for n in NAMES}
    rng = random.Random(11)
    seen = set()
    for _ in range(120):
        for n, data in originals.items():
            (root / n).write_bytes(data)
        seen.add(mutate(rng, root, files))
        old_kind, old = outcome(old_verifier(), root, prior)
        new_kind, new = outcome(W.verify_official_weights_direct, root, prior, buffer_bytes=SMALL)
        assert old_kind == new_kind
        if old_kind == 'ok':
            assert {k: new[k] for k in old} == old
            continue
        assert type(new) is type(old)
        if isinstance(old, ValueError) and str(old).startswith('Phi4 weights fingerprint mismatch: '):
            assert str(new).startswith(str(old) + ' {') and new.diagnostics['failed']
            assert json.loads(str(new)[len(str(old)) + 1:]) == new.diagnostics
        else:
            assert new.args == old.args
    assert len(seen) >= 15


# ---------------------------------------------------------------- mismatch diagnostics

def test_digest_mismatch_message_and_diagnostics(weights, monkeypatch):
    root, prior, files = weights
    monkeypatch.setenv('SOME_TOKEN', SECRET)
    target = files[6]
    path = root / target['name']
    data = bytearray(path.read_bytes()); data[-1] ^= 0xff; path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match='^Phi4 weights fingerprint mismatch: ' + target['name'] + ' {') as info:
        W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    diag = info.value.diagnostics
    assert set(diag) == DIAG_KEYS
    assert diag['failed'] == ['digest_mismatch', 'official_digest_mismatch'] and diag['stage'] == 'compare'
    assert diag['actual_digest'] == hashlib.sha256(bytes(data)).hexdigest() and diag['actual_size'] == len(data)
    assert diag['expected'] == dict(bytes=target['bytes'], sha256=target['sha256'], official_lfs_sha256=target['official_lfs_sha256'])
    assert diag['manifest_index'] == 6 and diag['bytes_read'] == len(data) and diag['eof_seen'] is True
    assert diag['fd_before'] == diag['fd_after'] and diag['path_before'] == diag['path_after']
    assert diag['realpath'] == os.path.realpath(path) and diag['io_mode'] == 'direct_O_DIRECT'
    text = str(info.value)
    assert SECRET not in text and MARKER.decode() not in text


def test_size_mismatch_classification(weights):
    root, prior, files = weights
    files[7]['bytes'] += 1
    write_manifest(root, files)
    with pytest.raises(ValueError, match='fingerprint mismatch') as info:
        W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert info.value.diagnostics['failed'] == ['size_mismatch']


def test_official_digest_mismatch_only(weights):
    root, prior, files = weights
    files[5]['official_lfs_sha256'] = 'a' * 64
    write_manifest(root, files)
    with pytest.raises(ValueError, match='fingerprint mismatch') as info:
        W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert info.value.diagnostics['failed'] == ['official_digest_mismatch']


def test_manifest_policy_unchanged(weights):
    root, prior, files = weights
    for overrides in (dict(revision='1' * 40), dict(repo='x/y'), dict(files=files[:7]),
                      dict(files=files[:7] + [dict(files[0], name='other.json')]), dict(files=files + files[:1])):
        write_manifest(root, overrides.pop('files', files), **overrides)
        with pytest.raises(ValueError, match='Official frozen Phi4 revision/files required'):
            W.verify_official_weights_direct(root, prior)


# ---------------------------------------------------------------- short reads, EINTR, EOF

def test_short_reads_resume_aligned_and_hash_exact_bytes(weights, monkeypatch):
    root, prior, files = weights
    real = os.preadv
    rng = random.Random(3)
    offsets = []
    def short(fd, buffers, offset, *rest):
        offsets.append(offset)
        count = real(fd, buffers, offset, *rest)
        return rng.randint(1, count) if count > 1 and rng.random() < .7 else count
    monkeypatch.setattr(os, 'preadv', short)
    result = W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert all(o % W.ALIGNMENT == 0 for o in offsets)
    assert sum(c['short_reads'] for c in result['file_checks']) > len(NAMES)
    assert sum(c['overlap_reread_bytes'] for c in result['file_checks']) > 0
    assert all(c['bytes_read'] == e['bytes'] for c, e in zip(result['file_checks'], files))


def test_eintr_is_resumed_without_a_second_pass(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    state = dict(raised=0)
    def interrupted(fd, buffers, offset, *rest):
        if state['raised'] < 3:
            state['raised'] += 1
            raise InterruptedError(errno.EINTR, 'interrupted')
        return real(fd, buffers, offset, *rest)
    monkeypatch.setattr(os, 'preadv', interrupted)
    result = W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert sum(c['bytes_read'] for c in result['file_checks']) == sum(SIZES)
    calls = [c['read_calls'] for c in result['file_checks']]
    assert all(c >= 1 for c in calls)


def test_file_ending_before_hashed_bytes_is_diagnosed_not_decided(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    last = {}
    def shrinking(fd, buffers, offset, *rest):
        # The EOF probe after an unaligned tail (re-reading the aligned floor) sees "no bytes" here.
        if last.get(fd) is not None and last[fd] % W.ALIGNMENT:
            last[fd] = None
            return 0
        last[fd] = real(fd, buffers, offset, *rest)
        return last[fd]
    monkeypatch.setattr(os, 'preadv', shrinking)
    result = W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    flagged = [c['name'] for c in result['file_checks'] if not c['read_consistent']]
    assert flagged == [n for n, s in zip(NAMES, SIZES) if s % W.ALIGNMENT]   # diagnosed, decision unchanged


def test_partial_transfers_without_progress_fail_closed(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    def stuck(fd, buffers, offset, *rest):
        return min(real(fd, buffers, offset, *rest), 1)             # never more than one byte of the block
    monkeypatch.setattr(os, 'preadv', stuck)
    before = open_fds()
    with pytest.raises(OSError, match='no progress') as info:
        W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    diag = info.value.diagnostics
    assert info.value.errno == errno.EIO and diag['failed'] == ['read_error'] and open_fds() == before
    assert diag['name'] == NAMES[2] and diag['read_calls'] == W.MAX_STALLED_READS + 2 and diag['bytes_read'] == 1


def test_tail_probe_never_issues_an_unaligned_request(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    def strict(fd, buffers, offset, *rest):
        if offset % W.ALIGNMENT or len(buffers[0]) % W.ALIGNMENT:
            raise OSError(errno.EINVAL, 'unaligned O_DIRECT request')
        return real(fd, buffers, offset, *rest)
    monkeypatch.setattr(os, 'preadv', strict)
    W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)


# ---------------------------------------------------------------- fail closed

def test_o_direct_refused_on_open_fails_closed_without_fallback(weights, monkeypatch):
    root, prior, _ = weights
    real = os.open
    def refusing(path, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            raise OSError(errno.EINVAL, 'Invalid argument')
        return real(path, flags, *args, **kwargs)
    monkeypatch.setattr(os, 'open', refusing)
    reads = []
    monkeypatch.setattr(os, 'preadv', lambda *a: reads.append(a))
    with pytest.raises(OSError) as info:
        W.verify_official_weights_direct(root, prior)
    error = info.value
    assert error.errno == errno.EINVAL and error.args == (errno.EINVAL, 'Invalid argument') and reads == []
    assert error.diagnostics['failed'] == ['open_error'] and error.diagnostics['direct_io_refused'] is True
    assert error.diagnostics['manifest_index'] == 0
    assert any('no buffered fallback' in n for n in error.__notes__)
    assert any(n.startswith('Phi4 weights verification diagnostics: ') for n in error.__notes__)


def test_o_direct_refused_on_read_fails_closed_and_closes_fd(weights, monkeypatch):
    root, prior, _ = weights
    original = OSError(errno.EINVAL, 'Invalid argument')
    def refusing(*_):
        raise original
    monkeypatch.setattr(os, 'preadv', refusing)
    before = open_fds()
    with pytest.raises(OSError) as info:
        W.verify_official_weights_direct(root, prior)
    assert info.value is original and open_fds() == before
    diag = info.value.diagnostics
    assert diag['failed'] == ['read_error'] and diag['stage'] == 'read' and diag['direct_io_refused'] is True
    assert diag['read_error'] == dict(type='OSError', errno=errno.EINVAL, bytes_read=0, offset=0)


def test_flag_not_in_effect_fails_closed(weights, monkeypatch):
    root, prior, _ = weights
    real = fcntl.fcntl
    monkeypatch.setattr(fcntl, 'fcntl', lambda fd, cmd, *a: real(fd, cmd, *a) & ~os.O_DIRECT if cmd == fcntl.F_GETFL else real(fd, cmd, *a))
    before = open_fds()
    with pytest.raises(W.DirectIOUnavailable, match='not in effect') as info:
        W.verify_official_weights_direct(root, prior)
    assert open_fds() == before and info.value.diagnostics['failed'] == ['open_error']
    assert info.value.diagnostics['o_direct_in_flags'] is False


def test_platform_without_o_direct_fails_closed(weights, monkeypatch):
    root, prior, _ = weights
    monkeypatch.delattr(os, 'O_DIRECT')
    with pytest.raises(W.DirectIOUnavailable, match='no buffered fallback'):
        W.verify_official_weights_direct(root, prior)


def test_missing_file_open_error_propagates_unchanged(weights):
    root, prior, _ = weights
    (root / NAMES[3]).unlink()
    with pytest.raises(FileNotFoundError) as info:
        W.verify_official_weights_direct(root, prior)
    diag = info.value.diagnostics
    assert diag['failed'] == ['open_error'] and diag['direct_io_refused'] is False
    assert diag['path_before']['unavailable'] == 'FileNotFoundError' and diag['error']['errno'] == errno.ENOENT


def test_stat_error_after_close_is_stat_error(weights, monkeypatch):
    root, prior, _ = weights
    original = OSError(errno.EIO, 'stat failed')
    real = pathlib.Path.stat
    def failing(self, *a, **k):
        if self.name == NAMES[2]:
            raise original
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, 'stat', failing)
    with pytest.raises(OSError) as info:
        W.verify_official_weights_direct(root, prior)
    assert info.value is original and info.value.diagnostics['failed'] == ['stat_error']


def test_non_oserror_propagates_same_object_and_base_exception_untouched(weights, monkeypatch):
    root, prior, _ = weights
    failure = RuntimeError('boom')
    monkeypatch.setattr(os, 'preadv', lambda *a: (_ for _ in ()).throw(failure))
    with pytest.raises(RuntimeError) as info:
        W.verify_official_weights_direct(root, prior)
    assert info.value is failure and info.value.diagnostics['failed'] == ['read_error']
    stop = KeyboardInterrupt()
    monkeypatch.setattr(os, 'preadv', lambda *a: (_ for _ in ()).throw(stop))
    before = open_fds()
    with pytest.raises(KeyboardInterrupt) as info:
        W.verify_official_weights_direct(root, prior)
    assert info.value is stop and not hasattr(stop, 'diagnostics') and open_fds() == before


def test_same_bytes_rewrite_during_read_passes_with_metadata_flag(weights, monkeypatch):
    root, prior, _ = weights
    real = os.preadv
    target = root / NAMES[7]
    state = dict(done=False)
    def touching(fd, buffers, offset, *rest):
        if not state['done'] and os.fstat(fd).st_ino == target.stat().st_ino and offset:
            state['done'] = True
            st = target.stat(); os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        return real(fd, buffers, offset, *rest)
    monkeypatch.setattr(os, 'preadv', touching)
    result = W.verify_official_weights_direct(root, prior, buffer_bytes=SMALL)
    assert state['done'] and result['file_checks'][7]['metadata_unchanged'] is False


def test_symlinked_shard_is_verified_with_realpath(weights, tmp_path):
    root, prior, files = weights
    target = tmp_path / 'elsewhere.bin'
    os.replace(root / NAMES[4], target); (root / NAMES[4]).symlink_to(target)
    W.verify_official_weights_direct(root, prior)
    files[4]['sha256'] = '0' * 64; write_manifest(root, files)
    with pytest.raises(ValueError) as info:
        W.verify_official_weights_direct(root, prior)
    assert info.value.diagnostics['realpath'] == str(target.resolve())


def test_buffer_size_validation():
    for bad in (0, 1000, W.ALIGNMENT + 1, W.BUFFER_BYTES * 2, 4096.0):
        with pytest.raises(ValueError, match='buffer'):
            W.verify_official_weights_direct('/nonexistent', '/nonexistent', buffer_bytes=bad)
