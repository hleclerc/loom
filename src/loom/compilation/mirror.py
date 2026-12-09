"""The C++ roots as the compiler sees them: ONE copy per root and per build directory, kept equal to the sources by content.

= Why

What a kernel or a unit is compiled against is part of its name and of its command line ( `JaxFfi.compile_and_register`,
`Build.object` ): two checkouts with different headers sharing the build directory must never share a binary. Naming them by the
absolute path of the roots did that, but also made every COPY of the same sources a stranger: a launcher that runs each job in a
fresh copy of the project ( errand's places ) recompiled every kernel and unit in each copy -- measured on a card machine, 103
recompilations of identical units in one day, 1.8 h of nvcc.

So the compiler is pointed at a copy of each root under the build directory ( `<build>/roots/<label>` ), whatever the root it comes
from: the same path in every checkout, hence the same names and the same command lines, and ninja sees the same files.
Before building, the copy is brought to the sources' CONTENT ( `Mirror.sync` ): a file whose content changed is rewritten ( a new
date: ninja rebuilds exactly what includes it, as it did on the sources ), an unchanged one is left alone, a removed one goes.
Two copies of the same sources thus share everything; two different ones take turns ( correct, only slower ).

= Locks

A build reads the copy while it compiles: it holds a SHARED `flock` on the root's lock for the whole of `Build.run`, and checks under
it that the copy holds its content; bringing the copy to another content takes the lock EXCLUSIVE ( it waits for the builds
reading it ). Where `flock` does not exist ( Windows ) there is no lock.

`LOOM_MIRROR_ROOTS=0`: the compiler reads the sources in place ( their path in the names again ).
"""
from contextlib import contextmanager, suppress
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import time

from .. import env


_SKIP_DIRS = { "__pycache__", ".git", ".errand" }
_RECHECK_SECONDS = 2.0                # how long a walk of the sources is trusted within a process ( edits in a long session )


def enabled() -> bool:
    return env.flag( "MIRROR_ROOTS", True )


class Mirror:
    """The copy of the root `source` under the build directory, `<build>/roots/<label>`."""

    def __init__( self, source: Path, label: str ):
        self.source = Path( source )
        self.label = label
        self._sums = {}               # rel path -> ( mtime_ns, size, sha1 ): a file read again only when it moved
        self._walked = None           # ( when, content id, { rel: sha1 } )

    @property
    def path( self ) -> Path:
        from . import build_dir
        return build_dir() / "roots" / self.label

    def _lock_path( self ) -> Path:
        from . import build_dir
        return build_dir() / "roots" / f"{ self.label }.lock"

    # ── the sources ──────────────────────────────────────────────────────────
    def content( self ):
        """`( content id, { rel: sha1 } )` of the sources, walked again at most every `_RECHECK_SECONDS`."""
        now = time.monotonic()
        if self._walked is not None and now - self._walked[ 0 ] < _RECHECK_SECONDS:
            return self._walked[ 1 ], self._walked[ 2 ]
        files = {}
        for dirpath, dirnames, filenames in os.walk( self.source ):
            dirnames[ : ] = sorted( d for d in dirnames if d not in _SKIP_DIRS and not d.startswith( "." ) )
            for f in filenames:
                if f.startswith( "." ) or f.endswith( ".pyc" ):
                    continue
                full = os.path.join( dirpath, f )
                rel = os.path.relpath( full, self.source )
                try:
                    st = os.stat( full )
                except OSError:
                    continue
                key = ( st.st_mtime_ns, st.st_size )
                old = self._sums.get( rel )
                if old is None or old[ :2 ] != key:
                    with open( full, "rb" ) as fh:
                        old = ( *key, hashlib.sha1( fh.read() ).hexdigest() )
                    self._sums[ rel ] = old
                files[ rel ] = old[ 2 ]
        ident = hashlib.sha256( json.dumps( sorted( files.items() ) ).encode() ).hexdigest()[ :24 ]
        self._walked = ( now, ident, files )
        return ident, files

    # ── the copy ─────────────────────────────────────────────────────────────
    def _manifest( self ) -> dict:
        try:
            return json.loads( ( self.path / ".loom-mirror.json" ).read_text() )
        except ( OSError, ValueError ):
            return {}

    def holds( self, ident ) -> bool:
        return self._manifest().get( "content" ) == ident

    def sync( self, ident, files ):
        """Brings the copy to `files` ( the sources' content `ident` ), under the root's exclusive lock."""
        with _flock( self._lock_path(), exclusive = True ):
            old = self._manifest()
            if old.get( "content" ) == ident:
                return
            had = old.get( "files", {} )
            root = self.path
            root.mkdir( parents = True, exist_ok = True )
            # the manifest goes first: a copy half brought is never taken for either content
            ( root / ".loom-mirror.json" ).unlink( missing_ok = True )
            changed = 0
            for rel, sha in files.items():
                dst = root / rel
                if had.get( rel ) == sha and dst.is_file():
                    continue
                dst.parent.mkdir( parents = True, exist_ok = True )
                tmp = dst.with_name( dst.name + f".loom-tmp-{ os.getpid() }" )
                shutil.copyfile( self.source / rel, tmp )
                os.replace( tmp, dst )
                changed += 1
            for rel in had:
                if rel not in files:
                    with suppress( OSError ):
                        ( root / rel ).unlink()
            tmp = root / f".loom-mirror.json.tmp-{ os.getpid() }"
            tmp.write_text( json.dumps( { "content": ident, "source": str( self.source ), "files": files } ) )
            os.replace( tmp, root / ".loom-mirror.json" )
            if changed and had:
                print( f"loom: { changed } file(s) of { self.source } brought to the compiler's copy ( { root } )",
                       file = sys.stderr, flush = True )


@contextmanager
def _flock( path: Path, exclusive: bool ):
    try:
        import fcntl
    except ImportError:
        yield
        return
    path.parent.mkdir( parents = True, exist_ok = True )
    fd = os.open( path, os.O_RDWR | os.O_CREAT, 0o644 )
    try:
        fcntl.flock( fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH )
        yield
    finally:
        os.close( fd )


_mirrors = {}                         # label -> Mirror ( one source per label in a process: the last registered )


def mirror_of( source: Path, label: str = None ) -> Mirror:
    """The copy of the root `source`, named `label` ( `<parent>-<name>` of the root by default: `sdot-include`, the same in every
    copy of the project )."""
    source = Path( source )
    label = label or f"{ source.parent.name }-{ source.name }"
    m = _mirrors.get( label )
    if m is None or m.source != source:
        m = _mirrors[ label ] = Mirror( source, label )
    return m


def compile_path( path ) -> Path:
    """What the compiler is given for `path`: its place in the copy when it is under a mirrored root, else `path`."""
    path = Path( path )
    if not enabled():
        return path
    for m in _mirrors.values():
        with suppress( ValueError ):
            return m.path / path.relative_to( m.source )
    return path


def readable( text: str ) -> str:
    """`text` ( a compiler's message ) with the copies' paths put back to the sources'."""
    for m in _mirrors.values():
        text = text.replace( str( m.path ), str( m.source ) )
    return text


@contextmanager
def in_sync():
    """Around a build: every mirrored root's copy holds the sources' content, and stays so ( shared locks ) until the end."""
    if not enabled() or not _mirrors:
        yield
        return
    mirrors = list( _mirrors.values() )
    for attempt in range( 100 ):
        wanted = [ m.content() for m in mirrors ]
        for m, ( ident, files ) in zip( mirrors, wanted ):
            if not m.holds( ident ):
                m.sync( ident, files )
        with _shared( [ m._lock_path() for m in mirrors ] ):
            if all( m.holds( ident ) for m, ( ident, _ ) in zip( mirrors, wanted ) ):
                yield
                return
        # another process brought a copy to its own content between our sync and our lock: again
    raise RuntimeError( "loom: the compiler's copies of the C++ roots keep changing under this build ( two checkouts with "
                        "different sources building at once? LOOM_MIRROR_ROOTS=0 reads the sources in place )" )


@contextmanager
def _shared( paths ):
    try:
        import fcntl
    except ImportError:
        yield
        return
    fds = []
    try:
        for p in paths:
            p.parent.mkdir( parents = True, exist_ok = True )
            fd = os.open( p, os.O_RDWR | os.O_CREAT, 0o644 )
            fds.append( fd )
            fcntl.flock( fd, fcntl.LOCK_SH )
        yield
    finally:
        for fd in fds:
            os.close( fd )
