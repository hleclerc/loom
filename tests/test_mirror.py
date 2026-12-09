"""The compiler's COPY of the C++ roots ( `compilation/mirror.py` ): two copies of the same sources ( a launcher that runs each job
in a fresh copy of the project ) share their kernels, and an edit rebuilds what includes the edited file, and only that.
"""
from pathlib import Path
import shutil
import tempfile
import time
import os

import loom
from loom import compilation
from loom.compilation import make_library, compile_roots
from loom.compilation import build as build_module
from loom.compilation import mirror
from errand import test


def _count_ninja_runs():
    original = build_module._Graph.run
    counter = { "runs": 0 }

    def counting( self, targets ):
        counter[ "runs" ] += 1
        return original( self, targets )

    build_module._Graph.run = counting
    return counter, lambda: setattr( build_module._Graph, "run", original )


class _Place:
    """A copy of a project: `<tmp>/mpkg/include` holding `mp_used.h` ( included ) and `mp_unused.h` ( not )."""

    def __init__( self, like = None ):
        self.top = Path( tempfile.mkdtemp( prefix = "loom-place-" ) ).resolve()
        self.root = self.top / "mpkg" / "include"
        if like is None:
            ( self.root / "mpkg" ).mkdir( parents = True )
            ( self.root / "mpkg" / "mp_used.h" ).write_text( "#define MP_VALUE 1\n" )
            ( self.root / "mpkg" / "mp_unused.h" ).write_text( "#define MP_OTHER 1\n" )
        else:
            shutil.copytree( like.root, self.root )

    def use( self ):
        """This copy is the registered root ( as importing the package from it would make it )."""
        compilation._registered_include_roots[ : ] = [ r for r in compilation._registered_include_roots if r.parent.name != "mpkg" ]
        compilation.register_include_root( self.root )
        return compile_roots()


def _build( work: Path, name: str ) -> Path:
    src = work / f"kernel{ loom.resolved_device().compiler.source_suffix() }"
    text = '#include <mpkg/mp_used.h>\nextern "C" int mp_value() { return MP_VALUE; }\n'
    if not ( src.exists() and src.read_text() == text ):
        src.write_text( text )
    return make_library( name, [ src ], loom.resolved_device(), work_dir = work )


if test( "two_copies_of_the_same_sources_share_their_build" ):
    build = Path( tempfile.mkdtemp( prefix = "loom-mirror-build-" ) ).resolve()
    saved = os.environ.get( "LOOM_BUILD_DIR" )
    os.environ[ "LOOM_BUILD_DIR" ] = str( build )
    work = build / "kernels" / "mp_kernel"
    work.mkdir( parents = True )
    name = f"mp_{ build.name[ -8: ] }{ '.dylib' if os.uname().sysname == 'Darwin' else '.so' }"
    try:
        a = _Place()
        roots_a = a.use()
        lib = _build( work, name )
        assert ( build / "roots" / "mpkg-include" / "mpkg" / "mp_used.h" ).is_file()
        before = lib.stat().st_mtime_ns

        # another copy, same content: the same roots for the compiler, nothing rebuilt, ninja not even started
        b = _Place( like = a )
        roots_b = b.use()
        assert roots_a == roots_b, ( roots_a, roots_b )
        counter, restore = _count_ninja_runs()
        try:
            _build( work, name )
        finally:
            restore()
        assert counter[ "runs" ] == 0, f"ninja ran { counter[ 'runs' ] } times for a copy of the same sources"
        assert lib.stat().st_mtime_ns == before

        # a file the kernel does not include changes in that copy: still nothing to do
        time.sleep( 0.02 )
        ( b.root / "mpkg" / "mp_unused.h" ).write_text( "#define MP_OTHER 2\n" )
        mirror._mirrors[ "mpkg-include" ]._walked = None
        _build( work, name )
        assert lib.stat().st_mtime_ns == before

        # the included one changes: rebuilt
        time.sleep( 0.02 )
        ( b.root / "mpkg" / "mp_used.h" ).write_text( "#define MP_VALUE 2\n" )
        mirror._mirrors[ "mpkg-include" ]._walked = None
        _build( work, name )
        assert lib.stat().st_mtime_ns > before, "an edited header did not rebuild what includes it"

        # back to the first copy: its content again, rebuilt again ( two different copies take turns )
        before = lib.stat().st_mtime_ns
        a.use()
        _build( work, name )
        assert lib.stat().st_mtime_ns > before
        assert ( build / "roots" / "mpkg-include" / "mpkg" / "mp_used.h" ).read_text() == "#define MP_VALUE 1\n"
    finally:
        compilation._registered_include_roots[ : ] = [ r for r in compilation._registered_include_roots if r.parent.name != "mpkg" ]
        if saved is None:
            os.environ.pop( "LOOM_BUILD_DIR", None )
        else:
            os.environ[ "LOOM_BUILD_DIR" ] = saved


if test( "a_compiler_error_names_the_sources_not_the_copy" ):
    build = Path( tempfile.mkdtemp( prefix = "loom-mirror-build-" ) ).resolve()
    saved = os.environ.get( "LOOM_BUILD_DIR" )
    os.environ[ "LOOM_BUILD_DIR" ] = str( build )
    work = build / "kernels" / "mp_bad"
    work.mkdir( parents = True )
    try:
        a = _Place()
        ( a.root / "mpkg" / "mp_used.h" ).write_text( "#define MP_VALUE 1\nthis is not C++;\n" )
        a.use()
        try:
            _build( work, f"mp_bad{ '.dylib' if os.uname().sysname == 'Darwin' else '.so' }" )
        except RuntimeError as e:
            assert str( a.root ) in str( e ), str( e )[ -2000: ]
            assert str( build / "roots" ) not in str( e ), str( e )[ -2000: ]
        else:
            raise AssertionError( "a broken header compiled" )
    finally:
        compilation._registered_include_roots[ : ] = [ r for r in compilation._registered_include_roots if r.parent.name != "mpkg" ]
        if saved is None:
            os.environ.pop( "LOOM_BUILD_DIR", None )
        else:
            os.environ[ "LOOM_BUILD_DIR" ] = saved
