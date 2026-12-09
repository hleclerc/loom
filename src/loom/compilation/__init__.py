from functools import cache
from pathlib import Path
import sys
import os
from .. import env


@cache
def loom_include_root() -> Path:
    """The `-I` root so `#include <loom/support/...>` resolves: `include/` next to this package. The repository
    lays its sources out as the installation does (`src/loom/include`), so a checkout, an editable install and a wheel
    all find it the same way."""
    root = Path( __file__ ).resolve().parents[ 1 ] / "include"
    if not ( root / "loom" / "support" ).is_dir():
        raise RuntimeError( f"loom: cannot locate the C++ header tree ({ root } has no loom/support) -- broken install?" )
    return root


# The C++ roots of the packages built ON loom (sdot's `sdot/include`, holding `sdot/` and
# `asimd/`): each registers its own at import (`register_include_root`), from a checkout or a
# wheel alike -- loom does not know who uses it. Generated headers live elsewhere, on their own
# root (`generated_headers.include_root()`).
_registered_include_roots = []


def register_include_root( path ):
    path = Path( path ).resolve()
    if path not in _registered_include_roots:
        _registered_include_roots.append( path )


def include_roots() -> list:
    """The roots of the HAND-WRITTEN C++ (loom's, then the registered ones), in order, where they are: what a lookup reads. The
    compiler is given their copies ( `compile_roots`, `mirror.py` )."""
    return [ loom_include_root(), *_registered_include_roots ]


def compile_roots() -> list:
    """The `-I` roots of the hand-written C++ as the compiler is given them: the build directory's copy of each ( `mirror.py` ),
    the same path whatever checkout they come from, so that two copies of the same sources share their kernels."""
    from .mirror import mirror_of, compile_path
    mirror_of( loom_include_root(), "loom-include" )
    for r in _registered_include_roots:
        mirror_of( r )
    return [ compile_path( r ) for r in include_roots() ]


def cpp_include_root():
    """The first registered root -- historically sdot's `sdot/include`. Prefer `include_roots()`."""
    if _registered_include_roots:
        return _registered_include_roots[ 0 ]
    return loom_include_root()


def build_dir():
    """Directory where compilation artifacts (.o, .a, shared libs) are stored: `cache_root() / "build"`,
    the per-user cache of the platform (`~/.cache/loom`, `~/Library/Caches/loom`, ...), or
    `LOOM_BUILD_DIR` when set (an explicit override, made absolute at the first call).

    Never the current directory, never the checkout: where a command is launched from, and which
    copy of the sources it runs, must not decide where its kernels go -- the same kernel built
    from two directories is ONE build. What a kernel is compiled against (which C++ roots, which
    runtime) is part of its NAME (see `JaxFfi.compile_and_register` and `Build.object`), so two
    checkouts with different sources share the directory without ever sharing a binary.

    The answer is CACHED per `LOOM_BUILD_DIR` value: it is asked on every generated header of every
    call (`generated_headers.shared_header`), and probing writability each time -- a `mkdir`, a
    probe file, an `unlink` -- was measured at a third of the per-call overhead of a small kernel.
    """
    override = env.var( "BUILD_DIR" )
    cached = _build_dir_cache.get( override )
    if cached is not None:
        return cached
    path = _build_dir_cache[ override ] = _resolve_build_dir( override )
    return path


_build_dir_cache = {}


def _resolve_build_dir( override ):
    path = Path( override ).expanduser().resolve() if override else cache_root() / "build"
    path.mkdir( parents = True, exist_ok = True )
    return path


def tag_as_cache( directory ):
    """Write a `CACHEDIR.TAG` ( https://bford.info/cachedir/ ) in `directory` if it has none: what it holds is regenerated,
    and a tool that copies or backs up a tree leaves it alone -- errand's sync among them, which then never sends it, never
    removes it, never reports it as a change. Best effort: a directory we cannot write in is left as it is."""
    directory = Path( directory )
    if directory not in _tagged:
        _tagged.add( directory )
        if alone := _alone():
            alone.tag( directory )
            return
        try:                                     # ( see `_alone` )
            if not ( directory / "CACHEDIR.TAG" ).exists():
                ( directory / "CACHEDIR.TAG" ).write_text( "Signature: 8a477f597d28d172789f06886806bc55\n# written by loom\n" )
        except OSError:
            pass


_tagged = set()
_cannot_write = set()


def _alone():
    """What errand's Python does by itself. TO REMOVE once every errand in use has it: a run is handed the Python of the program that
    launched it, which may be older than the `errand-lib` loom depends on. None then; `$ERRAND_CACHES` is there, being in a run."""
    try:
        from errand import alone
    except ImportError:
        return None
    return alone


def _can_write( path: Path ) -> bool:
    if alone := _alone():
        return alone.can_write( path )
    try:
        path.mkdir( parents = True, exist_ok = True )
    except OSError:
        return False
    return os.access( path, os.W_OK | os.X_OK )


def cache_root() -> Path:
    """Where loom keeps what it can make again: `LOOM_CACHE_DIR` if set, otherwise what errand's Python gives a library
    ( `errand.library_cache` ): in a run, the caches of the place it runs on ( `$ERRAND_CACHES/loom`, errand's ADR 0019 ); by hand, the
    user's own (`~/.cache/loom`, `~/Library/Caches/loom`, `%LOCALAPPDATA%/loom/cache`), else a temporary directory of this user's alone:
    what is loaded from a cache is code. Tagged as a cache. A `LOOM_CACHE_DIR` that cannot be written is said, once."""
    override = env.var( "CACHE_DIR" )
    if override:
        path = Path( override ).expanduser()
        if _can_write( path ):
            tag_as_cache( path )
            return path
        if path not in _cannot_write:
            _cannot_write.add( path )
            print( f"loom: { path } ( LOOM_CACHE_DIR ) cannot be written: looking for another cache", file = sys.stderr )
    if alone := _alone():
        return alone.library_cache( "loom" )
    if given := os.environ.get( "ERRAND_CACHES" ):
        if _can_write( Path( given ) / "loom" ):
            tag_as_cache( Path( given ) / "loom" )
            return Path( given ) / "loom"
    raise RuntimeError( "this errand is older than the errand-lib loom needs: update it, or set LOOM_CACHE_DIR" )


def include_dirs( externals = () ) -> list:
    """All the `-I` of a compilation: the C++ sources (loom, then the registered packages), the
    generated headers (under the build directory), and the external libraries `externals` that the
    kernel asks for (`externals.py`, downloaded at the first request)."""
    from .generated_headers import include_root
    from .externals import external_include_dirs
    return [ *compile_roots(), include_root(), *external_include_dirs( externals ) ]


from .externals import register_external as register_external


dependencies = {}      # name of a library built here -> the libraries it needs beside it (the runtime, the units), for a catalogue


def make_library( lib_name, src_paths, device, *, extra_flags = None, sources = (), work_dir = None,
                  include_overlay = None, externals = () ):
    """Compile & link `src_paths` into a shared library with the compiler of `device`, through
    the build graph (see `build.py`).

    `work_dir`: the directory PRIVATE to this library. What belongs to nobody else -- the
    generated source and its object -- lives there, and goes away with it when it is erased; the
    domain units (`sources`) stay in the common graph, since they have dependents. Without
    `work_dir`, everything goes into the common graph (the catalogue, the C++ tests).

    Emits a relocatable shared object meant to be `dlopen`ed at runtime (e.g. to expose an XLA
    FFI handler symbol to Jax), linked against the runtime library (`libloom_runtime`: the
    process's thread pool). The output file name is taken verbatim, so callers are expected to
    make it unique -- typically a content hash of the sources + the compiler's `build_signature`
    (see `JaxFfi`).

    `sources`: extra units, `( path, defines )`, built once per (source, defines, compiler) into a shared library
    that all the kernels asking for it link (`Build.unit_library`; its entry points are declared
    `visibility( "default" )`, kernels being compiled hidden) -- the domain code one does not want to
    reinstantiate in every kernel (a density, a dimension: macros choose, the `.o` is made once).

    `include_overlay`: an include root searched FIRST by `src_paths` (not by the domain units) --
    the generated headers this kernel rendered, written into its own directory (see
    `generated_headers.py`), so it never compiles against another call's version of them.

    `externals`: the external libraries (`externals.py`) the kernel asks for -- on the `-I` of its
    objects AND of the units it links, which are the ones that usually include them.

    Rebuilds are ninja's business: a target is remade iff one of ITS inputs (the exact header
    closure, from the compiler's depfile) changed. `SDOT_FORCE_BUILD=1` remakes it regardless.
    Returns the path to the built library.
    """
    from .build import Build
    with Build( device, work_dir = work_dir, externals = externals ) as b:
        # the generated source has no dependent: its object is PRIVATE to this library
        objects = [ b.object( p, extra_flags = extra_flags or [], shared = work_dir is None,
                              include_first = [ include_overlay ] if include_overlay else [] )
                    for p in src_paths ]
        # a domain unit is a SHARED LIBRARY of its own, made once per (source, defines, compiler) and linked by every kernel
        # that asks for it -- not an object linked into each of them, which copied it into every library of a catalogue
        runtime = b.runtime_library()
        units = [ b.unit_library( p, defines, runtime ) for p, defines in sources ]
        lib = b.shared_library( ( work_dir or build_dir() ) / lib_name, objects, [ runtime, *units ] )
        b.run( [ lib ] )
        # what the kernel needs beside it in a catalogue: the units it links, and theirs
        closure, todo = [], list( units )
        while todo:
            u = todo.pop( 0 )
            if u not in closure:
                closure.append( u )
                todo += b.unit_needs.get( u, [] )
    dependencies[ lib_name ] = [ runtime, *closure ]
    return lib


def make_executable( exe_name, src_paths, device, *, extra_flags = None, sources = () ):
    """Compile & link `src_paths` into an executable (the C++ tests). Same graph, same runtime
    library, as `make_library`."""
    from .build import Build
    with Build( device ) as b:
        objects = [ b.object( p, extra_flags = extra_flags or [] ) for p in src_paths ]
        objects += [ b.object( p, defines ) for p, defines in sources ]
        exe = b.executable( build_dir() / exe_name, objects, [ b.runtime_library() ] )
        b.run( [ exe ] )
    return exe
