"""loom launched by hand: errand's Python is there ( a dependency ), no run of errand's, and not its program. The cache is then the user's
own, and is tidied by hand; only what dispatches wheels needs the program."""
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from errand import test

WORKER = Path( __file__ ).with_name( "cache_journal_worker.py" ).resolve()
# by hand: the errand-lib of the environment, not the one a run is handed
SRC    = str( Path( __file__ ).resolve().parents[ 1 ] / "src" )
# the program of the environment these tests run in is beside its Python: hidden
HEAD   = "import sys\nsys.executable = '/nowhere/python'\n"


def python( code, *args, cwd = None, **env ):
    e = { k: v for k, v in os.environ.items() if not k.startswith( ( "ERRAND", "LOOM_CACHE", "LOOM_BUILD" ) ) }
    e.update( { "PYTHONPATH": SRC, "LOOM_FRAMEWORK": "numpy", **env } )
    e = { k: v for k, v in e.items() if v is not None }
    return subprocess.run( [ sys.executable, "-c", code, *args ], env = e, cwd = cwd, capture_output = True, text = True )


RUN = f"import runpy, sys\nsys.argv = [ 'worker', *sys.argv[ 1: ] ]\nrunpy.run_path( { str( WORKER )!r}, run_name = '__main__' )\n"
WHERE = "from loom.compilation import cache_root\nprint( cache_root() )\n"


if test( "a kernel is compiled, kept in the user's own cache, and served again" ):
    home = Path( tempfile.mkdtemp( prefix = "loom-home-" ) ).resolve()
    for again in ( False, True ):
        r = python( RUN, HOME = str( home ), XDG_CACHE_HOME = None )
        assert r.returncode == 0, r.stderr[ -3000: ]
        assert "errand" not in r.stderr, r.stderr
    kept = home / ( "Library/Caches/loom" if sys.platform == "darwin" else ".cache/loom" )
    assert len( list( ( kept / "build" / "kernels" ).iterdir() ) ) == 1, "compiled again, or elsewhere"
    assert "[1/" not in r.stdout, r.stdout                           # ( the second time, nothing is )


if test( "a cache that was asked for and cannot be written is said, and another is used" ):
    tmp = Path( tempfile.mkdtemp( prefix = "loom-home-" ) ).resolve()
    ( tmp / "file" ).write_text( "" )                                # not a directory: nobody writes in it, root included
    for name in ( "LOOM_CACHE_DIR", "ERRAND_CACHES" ):
        r = python( WHERE, HOME = str( tmp ), XDG_CACHE_HOME = None, **{ name: str( tmp / "file" / "x" ) } )
        assert r.returncode == 0 and Path( r.stdout.strip() ).is_relative_to( tmp ), r
        assert name in r.stderr and "cannot be written" in r.stderr, r.stderr
    r = python( WHERE, HOME = str( tmp ), ERRAND_CACHES = str( tmp / "caches" ) )
    assert r.stdout.strip() == str( tmp / "caches" / "loom" ) and not r.stderr, r


if test( "with nowhere of one's own, a temporary directory -- never one another may write in" ):
    if os.name != "nt":
        tmp = Path( tempfile.mkdtemp( prefix = "loom-home-" ) ).resolve()
        ( tmp / "file" ).write_text( "" )
        nowhere = { "HOME": str( tmp / "file" / "home" ), "XDG_CACHE_HOME": str( tmp / "file" / "x" ), "TMPDIR": str( tmp / "t" ) }
        ( tmp / "t" ).mkdir()
        r = python( WHERE, **nowhere )
        made = tmp / "t" / f"loom-cache-{ os.getuid() }"
        assert r.returncode == 0 and r.stdout.strip() == str( made ) and stat.S_IMODE( made.stat().st_mode ) == 0o700, r
        made.chmod( 0o777 )
        r = python( WHERE, **nowhere )
        assert r.returncode != 0 and "no cache directory for loom" in r.stderr, r
        # a link to somewhere else is not it
        made.chmod( 0o700 )
        made.rename( tmp / "t" / "real" )
        made.symlink_to( tmp / "t" / "real" )
        assert python( WHERE, **nowhere ).returncode != 0


if test( "a cache is tidied by hand: what was not used for a while, or the objects alone" ):
    cache = Path( tempfile.mkdtemp( prefix = "loom-cli-" ) ).resolve()
    env = { "LOOM_CACHE_DIR": str( cache ) }
    for value in ( "1", "2" ):
        assert python( RUN, value, **env ).returncode == 0
    kernels = sorted( ( cache / "build" / "kernels" ).iterdir() )
    assert len( kernels ) == 2
    old = 1_000_000_000                                              # both made long ago...
    for k in kernels:
        os.utime( k, ( old, old ) )
    cli = "import sys\nfrom loom.compilation.cli import main\nmain( sys.argv[ 1: ] )\n"
    r = python( cli, "prune", "--older-than", "1", **env )           # ... and used today, as the journal says
    assert r.returncode == 0 and len( list( ( cache / "build" / "kernels" ).iterdir() ) ) == 2, r
    r = python( cli, "prune", "--objects", "--dry-run", **env )
    assert r.returncode == 0 and "to erase" in r.stdout and all( list( k.glob( "*.o" ) ) for k in kernels ), r
    r = python( cli, "prune", "--objects", **env )
    assert r.returncode == 0 and not any( list( k.glob( "*.o" ) ) for k in kernels ), r
    r = python( RUN, "1", **env )
    assert r.returncode == 0 and "[1/" not in r.stdout, r            # served without
    r = python( cli, "catalogue", "sdot", **env )
    assert r.stdout.strip().startswith( str( cache / "catalogues" / "sdot" ) ), r


if test( "the wheel of this machine needs no errand program, and what dispatches says it does" ):
    tmp = Path( tempfile.mkdtemp( prefix = "loom-release-" ) ).resolve()
    ( tmp / "src" / "mypkg" ).mkdir( parents = True )
    ( tmp / "pyproject.toml" ).write_text( '[project]\nname = "mypkg"\nversion = "2026.1.1.1"\n[tool.loom.release]\nplatforms = ["macos-arm64", "linux-x86_64"]\n' )
    r = python( "from loom import release as R\nR.main( [ 'show_version' ] )\n", cwd = tmp )
    assert r.returncode == 0 and r.stdout.startswith( "2026.1.1.1" ), r
    r = python( HEAD + "from loom import release as R\nR.main( [ 'dispatch_wheels', 'macos-arm64' ] )\n", cwd = tmp, PATH = "/nowhere" )
    assert r.returncode != 0 and "pip install errand-run" in r.stderr and "Traceback" not in r.stderr, r


if test( "what a test lacks is errand's skip, with no run either" ):
    r = python( "import errand\nfrom loom.testing.need import need\ntry:\n    need( 'grad' )\nexcept BaseException as e:\n    print( type( e ).__module__.split( '.' )[ 0 ], type( e ).__name__, e )\n" )
    assert r.returncode == 0 and r.stdout.startswith( "errand " ) and "needs autodiff" in r.stdout, r
