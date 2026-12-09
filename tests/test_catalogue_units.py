"""A kernel the catalogue does not hold links the UNITS the catalogue holds ( `catalogue.lookup_unit` ): a program that writes its
heavy code as an `FfiModule` behind light handlers gets the module from the catalogue even when a call of an unforeseen shape
makes a new handler -- only the handler is compiled.
"""
from pathlib import Path
import os
import tempfile

import loom
from loom.testing import host
from loom.compilation import catalogue, dependencies
from loom.compilation.FfiCode import FfiCode
from loom.compilation import FfiModule
from loom.tensor import Axis, IntTensor, ShapeVar
from errand import test


def _module():
    return loom.FfiModule(
        "catalogued_heavy",
        header = "namespace catheavy { LOOM_EXPORT sdot::SI heavy( sdot::SI x ); }",
        source = "namespace catheavy { sdot::SI heavy( sdot::SI x ) { return 7 * x; } }",
        includes = [ "loom/support/common_types.h" ],
    )


def _code( tag ):
    # `tag`: a comment, hence another source -- another kernel for the catalogue, the same module
    return f"""
    // { tag }
    namespace {{
        struct Setter {{
            SI v[ 3 ];
            HD void operator()( auto coords, auto &&args, auto batch_axes ) const {{ args.outputs.res( coords ) = v[ coords[ num ] ]; }}
        }};
        void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {{
            queue.run_parallel( Setter{{ {{ catheavy::heavy( 1 ), catheavy::heavy( 2 ), catheavy::heavy( 3 ) }} }}, args.outputs.res.domain(), args, batch_axes );
        }}
    }}
    """


def _call( name, tag ):
    num = Axis( ShapeVar( 3 ), name = "num" )
    res = IntTensor[ num ]()
    loom.ffi_call( name, FfiCode( code = _code( tag ), sources = [ _module() ] ), res = loom.out( res ) )
    return host( res.value ).reshape( -1 ).tolist()


if test( "a_kernel_missing_from_the_catalogue_links_the_module_it_holds" ):
    saved = { k: os.environ.get( k ) for k in ( "LOOM_BUILD_DIR", "LOOM_KERNELS" ) }
    out = Path( tempfile.mkdtemp( prefix = "loom-catunits-" ) ).resolve()
    suffix = catalogue.library_suffix()
    try:
        # collected in a build directory of its own: the kernel and the module's library land in the catalogue
        os.environ[ "LOOM_BUILD_DIR" ] = str( out / "build-a" )
        with catalogue.collect( out / "cat" ):
            assert _call( f"test_catunits_a_{ out.name[ -6: ] }", "a" ) == [ 7, 14, 21 ]
        held = list( ( out / "cat" ).glob( f"*/*loom_unit_{ _module().stem }_*{ suffix }" ) )
        assert len( held ) == 1, list( ( out / "cat" ).rglob( "*" ) )

        # another build directory, another kernel naming the same module: the module comes from the catalogue
        os.environ[ "LOOM_BUILD_DIR" ] = str( out / "build-b" )
        FfiModule._written.clear()                   # ( its text is written again in this build directory, as a new process would )
        os.environ[ "LOOM_KERNELS" ] = "auto"
        catalogue.register_catalogue( out / "cat" )
        name = f"test_catunits_b_{ out.name[ -6: ] }"
        assert _call( name, "b" ) == [ 7, 14, 21 ]
        assert not list( ( out / "build-b" ).rglob( f"*loom_unit_{ _module().stem }_*{ suffix }" ) ), "the module was compiled again"
        assert any( Path( p ) == held[ 0 ] for deps in dependencies.values() for p in deps ), "the kernel does not link the catalogue's module"
    finally:
        if out / "cat" in catalogue._roots:
            catalogue._roots.remove( out / "cat" )
        for k, v in saved.items():
            if v is None:
                os.environ.pop( k, None )
            else:
                os.environ[ k ] = v
