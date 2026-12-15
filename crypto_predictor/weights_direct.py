"""Phi-4 weight verification with direct I/O (O_DIRECT), fail closed, with structured diagnostics.

Same manifest policy and the same accept/reject predicate as scripts/highres_probe.verify_official_weights
(repo microsoft/phi-4 at REVISION, exactly the 8 expected names, post-read size == bytes, digest == sha256,
digest == official_lfs_sha256 when that entry is truthy); expected values are unchanged and come only from
the local download manifest. Only the read path differs:

  * every file is opened with os.open(O_RDONLY | O_DIRECT); the descriptor's F_GETFL must show O_DIRECT;
  * every read is os.preadv into ONE reusable page-aligned anonymous mmap buffer (4 MiB) at a block-aligned
    file offset with a block-multiple length; a short read (the file tail or a partial transfer) is resumed
    from the aligned floor of the current position and the already hashed overlap is skipped, so no unaligned
    O_DIRECT request is ever issued; EOF is a read that returns no new byte;
  * hashlib.sha256 runs over exactly the bytes returned; memory is bounded by the one buffer.

There is no buffered fallback: if the platform, the filesystem or the kernel refuses O_DIRECT (EINVAL on
open or read, or the flag absent from F_GETFL) verification fails with the original exception. The only
I/O claim is "opened with O_DIRECT and the kernel accepted it"; this does not prove that the page cache was
bypassed or which component produced the bytes. Diagnostics never alter the decision, never contain file
contents, exception messages, environment values or credentials, and no read pass is retried.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import mmap
import os
import time
from pathlib import Path

REVISION = '2db69c1c3e91a05d2c64a3185acfbaf36f744e25'
REPO = 'microsoft/phi-4'
EXPECTED_NAMES = frozenset({'config.json', 'model.safetensors.index.json'}
                           | {f'model-{i:05d}-of-00006.safetensors' for i in range(1, 7)})
ALIGNMENT = 4096                      # offset, length and buffer alignment (>= any logical block size here)
BUFFER_BYTES = 4 * 1024 * 1024        # one reusable buffer; a multiple of ALIGNMENT and of the page size
MAX_STALLED_READS = 64                # consecutive partial transfers without a new byte before failing closed
POLICY = 'full current SHA256 verification; reviewed load_phi4 checks'
IO_MODE = 'direct_O_DIRECT'
IO_NOTE = ('os.open(O_RDONLY|O_DIRECT) accepted by the kernel (O_DIRECT present in F_GETFL); aligned os.preadv '
           'into one page-aligned anonymous mmap buffer; claim limited to "opened with O_DIRECT and the kernel '
           'accepted it": no proof that the page cache was bypassed; no buffered fallback; no retry')
REFUSED_NOTE = 'O_DIRECT refused (EINVAL); verification fails closed, no buffered fallback'


class DirectIOUnavailable(OSError):
    """O_DIRECT/preadv not available on this platform or not in effect on the descriptor (fail closed)."""


def verify_official_weights_direct(weights, prior_path, *, buffer_bytes=BUFFER_BYTES):
    """Local full SHA-256 checks of the frozen Phi-4 files through O_DIRECT reads; raises on any failure."""
    if (type(buffer_bytes) is not int or buffer_bytes <= 0 or buffer_bytes % ALIGNMENT
            or buffer_bytes % mmap.PAGESIZE or buffer_bytes > BUFFER_BYTES):
        raise ValueError('buffer must be a positive multiple of the alignment and page size, at most 4 MiB')
    if not hasattr(os, 'O_DIRECT') or not hasattr(os, 'preadv'):
        raise DirectIOUnavailable(errno.EINVAL, 'O_DIRECT/preadv unavailable on this platform; no buffered fallback')
    weights = Path(weights)
    manifest = json.loads((weights / 'download-manifest.json').read_text())
    expected = set(EXPECTED_NAMES)
    if manifest.get('repo') != REPO or manifest.get('revision') != REVISION or len(manifest['files']) != 8 or {e['name'] for e in manifest['files']} != expected:
        raise ValueError('Official frozen Phi4 revision/files required')
    buffer = mmap.mmap(-1, buffer_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
    try:
        aligned = _buffer_address(buffer) % ALIGNMENT == 0
        if not aligned:
            raise DirectIOUnavailable(errno.EINVAL, 'direct I/O buffer is not page aligned')
        checked = []
        with memoryview(buffer) as view:
            for index, entry in enumerate(manifest['files']):
                checked.append(_verify_entry(weights, index, entry, view))
    finally:
        buffer.close()
    return dict(manifest=manifest, policy=POLICY, file_checks=checked, io_mode=IO_MODE, io_note=IO_NOTE,
                alignment=ALIGNMENT, buffer_bytes=buffer_bytes, buffered_fallback=False, retries=0,
                prior_evidence=str(prior_path), prior_evidence_sha256=hashlib.sha256(Path(prior_path).read_bytes()).hexdigest())


def _verify_entry(weights, index, entry, view):
    path = weights / entry['name']
    started = time.monotonic()
    # Diagnostics are observed in the deciding pass only; they never alter the predicate below.
    diag = dict(name=entry['name'], manifest_index=index, realpath=_realpath(path), stage='open', failed=[],
                io_mode=IO_MODE, io_note=IO_NOTE, alignment=ALIGNMENT, buffer_bytes=len(view),
                expected=dict(bytes=entry.get('bytes'), sha256=entry.get('sha256'),
                              official_lfs_sha256=entry.get('official_lfs_sha256')),
                actual_size=None, actual_digest=None, bytes_read=0, eof_seen=False, read_error=None,
                read_calls=0, short_reads=0, overlap_reread_bytes=0, interrupted_reads=0, shrank_during_read=False,
                o_direct_in_flags=None, fd_before=None, fd_after=None, path_before=_identity(os.stat, path),
                path_after=None, seconds=None)
    reader = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT | getattr(os, 'O_CLOEXEC', 0))
        try:
            diag['fd_before'] = _identity(os.fstat, fd)
            diag['o_direct_in_flags'] = bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT)
            if not diag['o_direct_in_flags']:          # still stage 'open': the kernel did not keep O_DIRECT
                raise DirectIOUnavailable(errno.EINVAL, 'O_DIRECT not in effect on the descriptor; no buffered fallback')
            diag['stage'] = 'read'
            reader = _DirectReader(fd, view)
            try:
                digest = reader.sha256()
            finally:
                diag.update(bytes_read=reader.bytes_read, eof_seen=reader.eof_seen, read_error=reader.error,
                            read_calls=reader.calls, short_reads=reader.short_reads,
                            overlap_reread_bytes=reader.overlap, interrupted_reads=reader.interrupted,
                            shrank_during_read=reader.shrank, fd_after=_identity(os.fstat, fd))
        except BaseException:
            try:                                          # the original exception stays primary
                os.close(fd)
            except OSError:
                pass
            raise
        diag['stage'] = 'close'
        os.close(fd)
        diag['stage'] = 'stat'
        after = path.stat()
    except Exception as exc:
        # Fail closed with the original exception object; diagnostics ride along as attribute and note.
        diag['failed'] = [dict(open='open_error', stat='stat_error').get(diag['stage'], 'read_error')]
        diag['error'] = dict(type=type(exc).__name__, errno=getattr(exc, 'errno', None))
        diag['direct_io_refused'] = getattr(exc, 'errno', None) == errno.EINVAL or isinstance(exc, DirectIOUnavailable)
        diag['path_after'] = _identity(os.stat, path)
        diag['seconds'] = time.monotonic() - started
        exc.diagnostics = diag
        if diag['direct_io_refused']:
            exc.add_note(REFUSED_NOTE)
        exc.add_note('Phi4 weights verification diagnostics: ' + _compact(diag))
        raise
    size = after.st_size
    diag.update(stage='compare', actual_size=size, actual_digest=digest, path_after=_fields(after),
                seconds=time.monotonic() - started)
    sizes = {v.get('size') for v in (diag['fd_before'], diag['fd_after']) if 'size' in v}
    official = entry.get('official_lfs_sha256')
    failed = [name for name, bad in (
        ('size_mismatch', size != diag['expected']['bytes']),
        ('digest_mismatch', digest != diag['expected']['sha256']),
        ('official_digest_mismatch', bool(official) and digest != official),
        ('short_or_long_read', any(s != reader.bytes_read for s in sizes) or not reader.eof_seen or reader.shrank),
        ('metadata_changed', diag['fd_before'] != diag['fd_after'] or diag['path_before'] != diag['path_after'])) if bad]
    if size != entry['bytes'] or digest != entry['sha256'] or (entry.get('official_lfs_sha256') and digest != entry['official_lfs_sha256']):
        diag['failed'] = failed
        error = ValueError('Phi4 weights fingerprint mismatch: ' + entry['name'] + ' ' + _compact(diag))
        error.diagnostics = diag
        raise error
    return dict(name=entry['name'], manifest_index=index, bytes_read=reader.bytes_read, size=size, digest_ok=True,
                eof_seen=reader.eof_seen, metadata_unchanged='metadata_changed' not in failed,
                read_consistent='short_or_long_read' not in failed, read_calls=reader.calls,
                short_reads=reader.short_reads, overlap_reread_bytes=reader.overlap,
                o_direct_in_flags=diag['o_direct_in_flags'], io_mode=IO_MODE, seconds=diag['seconds'])


class _DirectReader:
    """Aligned preadv loop over one descriptor into the shared buffer; hashes exactly the new bytes returned."""

    def __init__(self, fd, view):
        self.fd, self.view = fd, view
        self.bytes_read = 0; self.eof_seen = False; self.error = None
        self.calls = 0; self.short_reads = 0; self.overlap = 0; self.interrupted = 0; self.shrank = False
        self.stalled = 0; self.offset = 0

    def sha256(self):
        try:
            return self._hash()
        except Exception as exc:
            self.error = dict(type=type(exc).__name__, errno=getattr(exc, 'errno', None),
                              bytes_read=self.bytes_read, offset=self.offset)
            raise

    def _hash(self):
        digest = hashlib.sha256()
        position = 0                                     # bytes hashed so far == next new byte offset
        length = len(self.view)
        while True:
            base = position - position % ALIGNMENT       # aligned offset; the skipped prefix is already hashed
            skip = position - base
            self.offset = base
            try:
                count = os.preadv(self.fd, [self.view], base)
            except InterruptedError:                     # EINTR without a raising handler: same request again
                self.interrupted += 1
                continue
            self.calls += 1
            if count < length:
                self.short_reads += 1
            if count <= skip:                            # no new byte in this transfer
                # read(2) returning 0 is EOF; a nonzero transfer without new bytes is EOF only if the file
                # does not extend past the hashed bytes (otherwise it was a partial transfer: resume).
                if count == 0 or os.fstat(self.fd).st_size <= position:
                    self.eof_seen = True
                    self.shrank = count < skip           # the file ended before bytes already hashed
                    self.overlap += count
                    return digest.hexdigest()
                self.stalled += 1
                if self.stalled > MAX_STALLED_READS:
                    raise OSError(errno.EIO, 'direct read made no progress; failing closed')
                continue
            self.stalled = 0
            self.overlap += skip
            with self.view[skip:count] as part:
                digest.update(part)
            self.bytes_read += count - skip
            position = base + count


def _buffer_address(buffer):
    holder = ctypes.c_char.from_buffer(buffer)
    try:
        return ctypes.addressof(holder)
    finally:
        del holder


def _fields(s):
    return dict(dev=s.st_dev, ino=s.st_ino, size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def _identity(call, target):
    """Diagnostic-only stat/fstat; an error is recorded as unavailable and never decides."""
    try:
        return _fields(call(target))
    except (OSError, ValueError) as exc:
        return dict(unavailable=type(exc).__name__, errno=getattr(exc, 'errno', None))


def _realpath(path):
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):
        return 'unavailable'


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
