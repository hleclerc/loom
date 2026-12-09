"""The jax-free half of a kernel call: what the CALL says, as C++.

`_render_call` turns a `FfiCode` and the buffers of a `CallArgsAnalysis` into the source of an
XLA-FFI-shaped handler. Nothing in it needs jax -- only the XLA FFI *API* (`ffi::BufferR2<ffi::F64>`,
`ffi::Result`, `Bind()`) is spelled in the generated text. `JaxFfi` compiles it against jaxlib's
header; `NumpyFfi` against a header of our own that gives the same spelling to plain numpy buffers
(`loom/support/numpy_ffi`). One generator, two ABIs.
"""
from __future__ import annotations
from pathlib import Path

from .CallArg_Errors import ERRORS_VAR_NAME

def call_signature( ca ):
    """What describes the CALL, and not the source: enough to answer "why is this kernel
    new?" (see `compilation/journal.py`).

    An argument enters it through its LOWERING FORM -- a buffer, a `NoneTensor` (unperturbed),
    a `ZeroTensor` (symbolically zero cotangent), a `FillTensor` -- plus its type and the
    extents the type carries. This is exactly the axis along which a backward multiplies."""
    # A node is described by WHAT IT HAS: `ca.tensors` mixes tensors, counts
    # (`CallArg_ShapeVar`: an `inst`, but a `ShapeVar` -- neither storage flags nor type extents)
    # and the call's error buffer (neither of the two). It is a report: it describes what it
    # finds and demands nothing.
    def describe( t ):
        if not t.io_category.is_bound:
            return "none"
        inst = getattr( t, "inst", None )
        if getattr( inst, "is_symbolic_zero", False ):
            return "zero"
        if getattr( inst, "is_fill", False ):
            return "fill"

        res = "out" if t.io_category.is_output else "in"
        dtype = getattr( t, "dtype", None )
        if dtype is not None:
            res += f" { dtype.cpp_name }"
        extents = getattr( t, "_dim_ct_extent", None )
        if extents:
            res += "[" + ",".join( "*" if e is None else str( e ) for e in extents ) + "]"
        return res

    res = { t.name: describe( t ) for t in ca.tensors }
    if ca.batch_axes:
        res[ "<batch>" ] = ",".join( ca.batch_axes )
    return res


# Full handler skeleton: input buffers are bound as FFI args, output buffers as FFI results,
# and each aggregate arg is materialized as a small `struct` of views over them, so the C++
# body can read and write `cell.<field>`.
_CALL_TEMPLATE = """\
{support_defines}{ffi_include}
#include <{queue_include}>
// the device is in the TYPE of everything below: the queue decides the memory space the kernel
// dereferences. `SDOT_QUEUE` is also what a hand-written header may read (`sdot/Queue.h`).
#define SDOT_QUEUE {queue_type}
namespace sdot {{ using Queue = SDOT_QUEUE; }}
#include <loom/support/algorithms/CartesianIndices.h>
#include <loom/support/kernels/run_parallel.h>
#include <loom/support/common_types.h>
#include <loom/support/Ct.h>
#include <loom/support/containers/TensorView.h>
#include <loom/support/containers/ShapeVarView.h>
#include <loom/support/containers/ErrorBuffer.h>
#include <loom/support/containers/NoneTensor.h>
#include <loom/support/containers/ZeroTensor.h>
#include <loom/support/containers/FillTensor.h>
#include <loom/support/containers/ScalarValue.h>
#include <cstdint>
#include <iostream>
#include <string>
#include <exception>

namespace ffi = {ffi_namespace};
using namespace sdot;

// the axes this call names, from their shared generated headers (`DEFINE_AXIS`), so anything
// below can spell them.
{axis_includes}

// the headers the arguments and the body asked for: the manual struct of each aggregate (which
// pulls in its own generated macros), then whatever the body listed for itself.
{extra_includes}

// what the body runs per item: a NAMED functor at namespace scope (never a lambda -- a device
// compiler is happier with a plain struct), rendered by the code object from the call's arguments.
{preamble}

// AN EXCEPTION OF THE BODY ends the call with an error, never in the frames of the framework that called it ( an exception
// that leaves an ffi handler unwinds through XLA's C frames: a SIGSEGV ). A failed allocation of the device outside the
// framework's pool ( a launch that finds the card full, `cuda_check` ) is RESOURCE_EXHAUSTED, like a refusal of the pool
static ffi::Error loom_body_exception( const char *what ) {{
    const std::string w = what ? what : "an exception that is not a std::exception";
    if ( w.find( "out of memory" ) != std::string::npos )
        return ffi::Error( ffi::ErrorCode::kResourceExhausted, "loom: out of memory on the device ( " + w + " ): the device is full "
                           "outside the framework's pool, another process may hold it. Free it, give the framework a smaller share "
                           "( XLA_PYTHON_CLIENT_MEM_FRACTION for Jax ), or run on the CPU ( LOOM_DEVICE=cpu )" );
    return ffi::Error( ffi::ErrorCode::kFailedPrecondition, "loom: the kernel's body raised: " + w );
}}

static ffi::Error sdot_ffi_impl( {params} ) try {{
    // the execution context of this call (the device is in the TYPE of everything below; how the
    // queue is obtained is the device's business, see `Device.cpp_queue_decl`).
    {queue_decl}

    // what the body iterates over: the multi-indices of the batch axes. Unmapped, that is a single
    // item -- the EMPTY multi-index -- and a `vmap` is what gives it axes. Named ones: the body
    // applies `batch_index` to a value, which selects the axes it has and ignores the others.
{batch_indices}

{decls}
{seeds}
    {{
{body}
    }}
{after_body}
    return ffi::Error::Success();
}} catch ( const std::exception &e ) {{
    return loom_body_exception( e.what() );
}} catch ( ... ) {{
    return loom_body_exception( nullptr );
}}

{entry}
"""

# the ONE exported symbol of a kernel library (everything else is hidden, see `HostCxx`): the declaration carries the
# visibility, the macro defines it. Its NAME is a define, not part of the source (the source is hashed into the kernel's name):
# `sdot_ffi_entry` in a library of its own, a unique name when a catalogue links many kernels into one library.
_ENTRY_NAME = """\
#ifndef SDOT_FFI_ENTRY
#define SDOT_FFI_ENTRY sdot_ffi_entry
#endif
extern "C" LOOM_EXPORT XLA_FFI_Error *SDOT_FFI_ENTRY( XLA_FFI_CallFrame * );
"""

_ENTRY_TYPED = _ENTRY_NAME + """\
XLA_FFI_DEFINE_HANDLER_SYMBOL( SDOT_FFI_ENTRY, sdot_ffi_impl,
    ffi::Ffi::Bind(){binds} );"""

# THE BODY AND THE ENTRIES. For a CPU kernel the generated source is split in two. The body ( everything above, down to `sdot_ffi_impl` )
# is written against `loom_raw` buffers ( `loom/support/ffi_body.h` ) and exported as one plain function; it is compiled ONCE, as a
# unit ( `FfiModule` ), whatever framework calls it. The entry of each framework is the small stub below: it decodes what its
# framework hands over -- Jax's XLA frame, or the pointer frame of Torch, Cupy and Numpy -- and calls the body.
_BODY_EXPORT = """\
// the body, as a function of plain buffers; its name is a define ( the source is hashed into the unit's name )
#ifndef LOOM_BODY
#define LOOM_BODY loom_body
#endif
extern "C" LOOM_EXPORT const char *LOOM_BODY( const loom_raw::Raw *bufs, const std::int64_t *attrs, const loom_raw::Context *context ) {{
    return sdot_ffi_impl( {args} ).msg;
}}"""

# Jax: the frame decoded by hand ( `loom/support/ffi_raw.h` )
_STUB_JAX = """\
#include <loom/support/export.h>
#include "xla/ffi/api/c_api.h"
#include <loom/support/ffi_raw.h>
extern "C" LOOM_EXPORT const char *{symbol}( const loom_raw::Raw *, const std::int64_t *, const loom_raw::Context * );
""" + _ENTRY_NAME + """\
XLA_FFI_Error *SDOT_FFI_ENTRY( XLA_FFI_CallFrame *frame ) {{
    if ( loom_raw::answer_metadata( frame ) || frame->stage != XLA_FFI_ExecutionStage_EXECUTE )
        return nullptr;
    static const int dtype[] = {{ {dtypes} }};
    static const int rank[] = {{ {ranks} }};
    static const char *const names[] = {{ {names} }};
    loom_raw::Raw bufs[ {nb} + 1 ];
    std::int64_t attrs[ {nt} + 1 ];
    if ( XLA_FFI_Error *e = loom_raw::decode( frame, {na}, {nr}, {nt}, dtype, rank, bufs, names, attrs ) )
        return e;
{context}
    const char *message = {symbol}( bufs, attrs, {context_arg} );
    return message ? loom_raw::fail( frame, message ) : nullptr;
}}"""

# Torch, Cupy, Numpy: the pointer frame ( `numpy_ffi/xla/ffi/api/ffi.h` ), buffers with their byte strides
_STUB_POINTER = """\
#include <loom/support/export.h>
#include <xla/ffi/api/ffi.h>
#include <loom/support/ffi_body.h>
extern "C" LOOM_EXPORT const char *{symbol}( const loom_raw::Raw *, const std::int64_t *, const loom_raw::Context * );
""" + _ENTRY_NAME + """\
XLA_FFI_Error *SDOT_FFI_ENTRY( XLA_FFI_CallFrame *frame ) {{
    // the body runs again, in the call, while a capacity overflows and the caller grows the outputs ( the frame's `regrow` )
    for ( int run = 0; ; ++run ) {{
        loom_raw::Raw bufs[ {nb} + 1 ];
        for ( int i = 0; i < {na}; ++i )
            bufs[ i ] = {{ frame->args[ i ].data, frame->args[ i ].dims, frame->args[ i ].strides_bytes }};
        for ( int i = 0; i < {nr}; ++i )
            bufs[ {na} + i ] = {{ frame->rets[ i ].data, frame->rets[ i ].dims, frame->rets[ i ].strides_bytes }};
        const loom_raw::Context context{{ frame->stream, frame->allocate, frame->allocate_context }};
        if ( const char *message = {symbol}( bufs, frame->attrs, &context ) ) {{
            static thread_local XLA_FFI_Error error;
            std::snprintf( error.message, sizeof error.message, "%s", message );
            return &error;
        }}
        if ( ! xla::ffi::detail::run_again( *frame, run ) )
            return xla::ffi::detail::regrow_error( *frame );
    }}
}}"""


def env_flag_on( name ):
    from .. import env
    return env.flag( name, True )


def raw_ffi_enabled( device = None, stream_param = None, scratch = None ):
    """Is the kernel split into a body shared by every framework and a small entry ( see above )? The default: the typed API's
    `Handler` template is a third to a half of a kernel's object code and a fifth of its compile time, and the body is then compiled
    once for Jax, Torch, Cupy and Numpy. On a card the entry also brings the stream and the memory pool ( `loom_raw::Context` ).
    `LOOM_RAW_FFI=0` goes back to the typed API everywhere."""
    from .. import env
    return env.flag( "RAW_FFI", True )


def _buffers_of( inputs, outputs ):
    import re
    def parse( t ):
        m = re.fullmatch( r"ffi::BufferR(\d)<ffi::(\w+)>", t )
        return int( m.group( 1 ) ), m.group( 2 )
    return [ parse( b.jax_ffi_type() ) for b in [ *inputs, *outputs ] ]


def _body_export( inputs, outputs, attrs, device, scratch ):
    bufs = _buffers_of( inputs, outputs )
    args = []
    stream = device.cpp_stream_param()
    if stream:                                              # `cudaStream_t xla_stream`
        args.append( f"reinterpret_cast<{ stream.rsplit( None, 1 )[ 0 ] }>( context->stream )" )
    if scratch and device.cpp_scratch_param():
        args.append( "loom_raw::ScratchAllocator( context )" )
    args += [ f"loom_raw::{ 'BufferR' + str( r ) }<loom_raw::{ e }>{{ bufs[ {i} ] }}" for i, ( r, e ) in enumerate( bufs[ :len( inputs ) ] ) ]
    args += [ f"ffi::Result<loom_raw::BufferR{ r }<loom_raw::{ e }>>{{ {{ bufs[ {i} ] }} }}" for i, ( r, e ) in enumerate( bufs ) if i >= len( inputs ) ]
    args += [ f"attrs[ {t} ]" for t in range( len( attrs ) ) ]
    return _BODY_EXPORT.format( args = ", ".join( args ) )


def _entry_stub( symbol, inputs, outputs, attrs, jax, on_card ):
    bufs = _buffers_of( inputs, outputs )
    # Jax: the stream and the pool of a card come from XLA's context
    context = ( "    loom_raw::GpuScope gpu( frame );\n    if ( XLA_FFI_Error *e = gpu.begin() )\n        return e;" if on_card else "" )
    return ( _STUB_JAX if jax else _STUB_POINTER ).format(
        symbol = symbol, context = context, context_arg = "&gpu.context" if on_card else "nullptr",
        dtypes = ", ".join( [ f"loom_raw::{ e }::dtype" for _, e in bufs ] or [ "0" ] ), ranks = ", ".join( [ str( r ) for r, _ in bufs ] or [ "0" ] ),
        names = ", ".join( [ f'"{ n }"' for n, _, _ in attrs ] or [ "nullptr" ] ), nb = len( bufs ), nt = len( attrs ),
        na = len( inputs ), nr = len( outputs ) )


def _batch_indices_decl( ca ):
    """`global_batch_indices`: the multi-indices the body iterates over.

    Unmapped, `CartesianIndices<Tuple<>>` -- one item, the empty multi-index. A `vmap` gives it a
    NAMED axis, whose extent is read from a buffer at run time (a batch size is an extent like any
    other: making it a literal would recompile the kernel for every batch size).

    That extent crosses BY VALUE, as an FFI attribute -- see `CallArgsAnalysis.batch_dim_expr`.
    Reading it off a buffer is what this used to do, and it was wrong: a leading dimension is a
    padded CAPACITY, so the body iterated over 32 slots for 20 cells, read the count buffer past
    its end, and let the garbage bound a loop over the geometry."""
    if not ca.batch_axes:
        return "    CartesianIndices<Tuple<>> global_batch_indices;"
    shape = ", ".join( "SI" for _ in ca.batch_axes )
    names = ", ".join( "_" + n for n in ca.batch_axes )
    sizes = ", ".join( ca.batch_dim_expr( n ) for n in ca.batch_axes )
    return ( f"    CartesianIndices<Tuple<{ shape }>,Tuple<{ names }>> "
             f"global_batch_indices{{ tuple( { sizes } ) }};" )


def _render_call( code, ca, device, raw = False ):
    """`_render_source`, plus the generated headers the rendering asked for ( `{ rel_path: content }` ):
    the kernel compiles against THOSE, from an include overlay of its own, never against the shared
    tree another call may have rewritten meanwhile (see `compilation/generated_headers.py`).

    Remembered: a call that repeats an earlier one -- same code, same shapes, other numbers -- gets the
    same text, so it is not rendered again (see `render_key.py`, which says when that is certain).

    `raw`: the caller can take a hand-decoded XLA frame (`loom/support/ffi_raw.h`) -- Jax's driver can, the pointer drivers
    bring their own frame."""
    from . import render_key
    if not render_key.enabled():
        return _render_uncached( code, ca, device, raw )

    key = render_key.render_key( code, ca, device )
    if key is None:
        return _render_uncached( code, ca, device, raw )
    key = ( key, bool( raw ) )

    hit = render_key.lookup( key )
    if hit is None:
        render_key.stats[ "miss" ] += 1
        res = _render_uncached( code, ca, device, raw )
        source, _, _, _, sources, headers = res
        render_key.store( key, ( source, sources, headers ) )
        return res

    render_key.stats[ "hit" ] += 1
    source, sources, headers = hit
    # what rendering would have done on the way: the call's headers are declared, so that the shared
    # tree and any collector around us see them
    from ..compilation.generated_headers import shared_header
    for rel_path, content in headers.items():
        shared_header( rel_path, content )
    inputs, outputs = _call_buffers( ca )
    res = ( source, inputs, outputs, _call_attrs( ca ), sources, dict( headers ) )
    if render_key.verifying():
        fresh = _render_uncached( code, ca, device, raw )
        _check_same( fresh, res, code )
    return res


def _check_same( fresh, cached, code ):
    names = ( "source", "inputs", "outputs", "attrs", "sources", "headers" )
    for name, a, b in zip( names, fresh, cached ):
        if name in ( "inputs", "outputs" ):
            same = [ id( x ) for x in a ] == [ id( x ) for x in b ]
        elif name == "attrs":
            same = [ tuple( x ) for x in a ] == [ tuple( x ) for x in b ]
        else:
            same = a == b
        if not same:
            raise RuntimeError( f"loom: the render cache gave a different `{ name }` for the call `{ code.name }` "
                                f"than rendering it again -- the key of `render_key.py` misses something the "
                                f"rendering reads" + ( "\n" + _first_difference( a, b ) if name == "source" else "" ) )


def _first_difference( a, b ):
    import difflib
    return "\n".join( list( difflib.unified_diff( a.splitlines(), b.splitlines(), "fresh", "cached", lineterm = "", n = 1 ) )[ :20 ] )


def _render_uncached( code, ca, device, raw = False ):
    from ..compilation.generated_headers import collecting_headers
    with collecting_headers() as headers:
        source, inputs, outputs, attrs, sources, body = _render_source( code, ca, device, raw )
    if body is not None:
        # the body is a unit of its own, compiled once whatever the framework: it is given the headers the call rendered, which
        # it includes by their names
        from ..compilation.FfiModule import FfiModule
        text, symbol = body
        module = FfiModule( code.cpp_base_name(), source = text, defines = { "LOOM_BODY": symbol }, files = headers, needs = sources,
                            suffix = device.compiler.source_suffix() )
        sources = ( module.unit(), )
    return ( source, inputs, outputs, attrs, sources, headers )


def _call_buffers( ca ):
    """The FFI buffers of the call, inputs then outputs -- which is the order XLA binds them in."""
    inputs = [ t for t in ca.tensors if t.io_category.is_input ]
    outputs = [ t for t in ca.tensors if t.io_category.is_output ]
    return inputs, outputs


def _call_attrs( ca ):
    """The scalars that are neither data nor structure -- a capacity bound, a bare `int` argument. They
    cross as XLA FFI ATTRIBUTES: baked into the call, not into the kernel, so a new value does not
    mean a new compilation. ( Extents need no attribute at all: XLA carries them next to the data.)
    Gathered by folding the node tree, each node answering for itself -- and NOT part of what the
    render cache remembers: they carry the VALUES of this call."""
    # imported here and not at the top: `JaxFfi` <-> `CallArgsAnalysis` depend on each other
    # (see the import of `CallArgsAnalysis` further down, already local for the same reason).
    from .CallArgsAnalysis import batch_attr_name

    attrs = [ a for n in ca.nodes() if hasattr( n, "jax_attrs" ) for a in n.jax_attrs() ]
    # the extent of each batch axis, BY VALUE: a plain count, of rank 0, read-only
    # and known to the host -- exactly what `CallArg_ShapeVar.as_scalar` sends across as an
    # attribute. A batch axis is not a special case on this point.
    attrs += [ ( batch_attr_name( n ), "int64_t", ca.batch_axis_size( n ) ) for n in ca.batch_axes ]
    return attrs


def _render_source( code, ca, device, raw_frame = False ):
    """The complete FFI handler source for this code bound to these buffers, and the attributes
    it expects.

    Inputs and outputs are disjoint buffers: an input is bound at the size its data actually
    has, an output is allocated at the capacity declared in Python. XLA FFI wants args before
    results, so the parameter list is inputs then outputs, `ca.tensors` fixing the order within
    each group.

    A root argument declares itself (`cpp_root_decl`): an aggregate as a `struct` of views over
    its buffers -- a *template*, hence the dedup of definitions by `type_name`, since the same
    class may appear twice in a call with different compile-time parameters -- and a bare
    tensor as the view itself, no wrapper needed.
    """
    inputs, outputs = _call_buffers( ca )
    attrs = _call_attrs( ca )

    # the headers the arguments ask for (an aggregate names its struct header), then whatever the
    # body itself listed. Collected blind: the call never knows which node brought a header, nor
    # that any of it is hand-written or generated behind the scenes.
    # the buffers of the `loom.scratch` arguments: the handler takes them from the allocator ( `_scratch_loop` )
    scratch_nodes = ca.scratch_buffers
    includes = []
    if code.wants_allocator or scratch_nodes:
        includes.append( "loom/support/kernels/Scratch.h" )
    if scratch_nodes:
        includes.append( "loom/support/kernels/ScratchBuffer.h" )
    for inc in [ i for arg_ca in ca.args.values() for i in arg_ca.cpp_includes() ] + list( code.includes ):
        if inc not in includes:
            includes.append( inc )

    # the units to LINK, collected the same blind way: `( path, defines )`, resolved against the
    # C++ source roots. Compiled once per (source, defines, compiler) by the build graph.
    # kept AS GIVEN (`sdot/x.cpp`, relative to the C++ roots): the path is part of the kernel's
    # key, and a catalogue key must be the same on every machine. Resolved at compile time.
    sources = []
    for src in [ s for arg_ca in ca.args.values() for s in getattr( arg_ca, "cpp_sources", lambda: () )() ] + list( code.sources ):
        if hasattr( src, "unit" ):                       # an `FfiModule`: its header comes with its unit
            if src.header_path not in includes:
                includes.append( src.header_path )
            src = src.unit()
        path, defines = ( src if isinstance( src, tuple ) else ( src, {} ) )
        item = ( str( path ), tuple( sorted( dict( defines ).items() ) ) )
        if item not in sources:
            sources.append( item )

    # a call on a card links the CUDA support unit ( `kernels/cuda_support.cu` ): the kernels that every call would otherwise
    # instantiate for its own view types, compiled once
    cuda_support = device.cpp_queue_type == "CudaQueue" and env_flag_on( "CUDA_SUPPORT" )
    if cuda_support:
        sources.append( ( "loom/support/kernels/cuda_support.cu", () ) )

    # XLA FFI binds in this order, and the handler's parameters must follow it: the platform
    # stream if the device runs on one (CUDA: the queue is BUILT on XLA's stream, so the call is
    # ordered with the rest of the program by the stream itself, see `CudaQueue.h`), then args,
    # results, and attributes.
    stream_param = device.cpp_stream_param()
    params = [ stream_param ] if stream_param else []

    # XLA's allocator, ON REQUEST ( `FfiCode( allocator = True )` ). It is bound as a `Ctx`, so
    # its place in the signature is that of its `Bind()` clause -- right after the stream, before
    # the arguments. And it is added ONLY if the body asked for it: a kernel's name is the hash
    # of its source, so a clause added unconditionally would recompile the whole repository.
    scratch = code.wants_allocator or bool( scratch_nodes )
    if scratch and device.cpp_scratch_param():
        params.append( device.cpp_scratch_param() )

    params += [ f"{ b.jax_ffi_type() } { b.ffi_name }" for b in inputs ]
    params += [ f"ffi::Result<{ b.jax_ffi_type() }> { b.ffi_name }" for b in outputs ]
    params += [ f"{ cpp_type } { name }" for name, cpp_type, _ in attrs ]

    binds = ( "\n        " + device.cpp_stream_bind() ) if stream_param else ""
    if scratch and device.cpp_scratch_bind():
        binds += "\n        " + device.cpp_scratch_bind()
    binds += "".join( f"\n        .Arg<{ b.jax_ffi_type() }>()" for b in inputs )
    binds += "".join( f"\n        .Ret<{ b.jax_ffi_type() }>()" for b in outputs )
    binds += "".join( f'\n        .Attr<{ cpp_type }>( "{ name }" )' for name, cpp_type, _ in attrs )

    # the error buffer comes FIRST: the values that can fail are built holding a view on it.
    decls = [ ca.errors.cpp_root_decl( ERRORS_VAR_NAME ) ]
    decls += [ ca_.cpp_root_decl( n ) for n, ca_ in ca.args.items() ]

    seeds = [ ca.errors.cpp_seed_root( ERRORS_VAR_NAME ) ]
    seeds += [ ca_.cpp_seed_root( n ) for n, ca_ in ca.args.items() if hasattr( ca_, "cpp_seed_root" ) ]

    # what gives the body the allocator, and what reports a refusal. XLA's pool can say
    # no, and `Scratch` turns that into a VALUE ( an empty view, a flag ) rather than an exception:
    # the body dereferences nothing, and it is here that the refusal becomes an error for XLA again.
    queue_decl = device.cpp_queue_decl()
    # the inputs the queue cannot see ( host buffers in a call on the card ): copied by the handler, freed when it returns
    if any( getattr( t, "transfer_space", None ) for t in ca.tensors ):
        includes.insert( 0, "loom/support/kernels/CudaTransfers.h" )
        queue_decl += "\n    CudaTransfers loom_transfers( queue );"
    body = code.code_for( ca )
    grads_struct, grads_decl, grads_check = _computed_grads( code )
    if grads_decl and not code.is_handler:
        # a `per_item` body runs on the device: its flags are set by its host hook, before the launch
        body = f"    {{\n{ code.forward.computed_grads }\n    }}\n" + body

    # THE ASSEMBLED ARGUMENTS -- two structs, because they do not live in the same place.
    #
    # `<name>_args` is HOST side: it carries `queue`, `machine`, `errors`, the call's arguments and
    # the io policy that Python deduced for each one ( `<name>_io` ). It is what the user's
    # `kernel` function receives.
    #
    # `<name>_kargs` is what crosses over to the KERNEL: same data, retyped into the kernel's
    # memory zone, without the `queue` ( which cannot cross ) and without the policies ( their
    # job is done ). It is what the functor receives. The crossing is a `kernel_form`, like
    # for any aggregate -- so `run_parallel` has nothing special to know.
    #
    # Emitted for the general form only: a `per_item` kernel gives back an unchanged source.
    args_struct = ""
    if code.is_handler:
        names = list( ca.args )
        kargs, hargs = code.args_name() + "_k", code.args_name()

        fields_k = [ ( "machine", "machine" ), ( "errors", ERRORS_VAR_NAME ) ]
        fields_k += [ ( n, n ) for n in names ]
        tp_k = ", ".join( f"class T_{ n }" for n, _ in fields_k )
        decl_k = "".join( f"    T_{ n } { n };\n" for n, _ in fields_k )

        fields_h = [ ( "queue", "queue", True ), ( "machine", "queue.machine()", False ),
                     ( "errors", ERRORS_VAR_NAME, False ) ]
        # THE ALLOCATOR, on request ( `FfiCode( allocator = True )` ): allocating is a
        # HOST operation, so it lives in `args` and not in the kernel form.
        #
        # It used to be called `args.scratch`, which collided head-on with the `args.scratch` group
        # -- a call's work buffers. Two different things bore the same name: this one ALLOCATES
        # during the call, those are already allocated. The name now says which is which.
        if scratch:
            fields_h.append( ( "allocator", "loom_alloc", True ) )
        # what an ADJOINT says it computes ( see `Kernels.computed_grads` ): written by the body,
        # host side, read back once it returns
        if grads_decl:
            fields_h.append( ( "computed_grads", "computed_grads", True ) )
        for n in names:
            fields_h.append( ( n, n, False ) )
            fields_h.append( ( f"{ n }_io", ca.args[ n ].cpp_io_expr(), False ) )
        tp_h = ", ".join( f"class T_{ n }" for n, _, _ in fields_h )
        decl_h = "".join( f"    T_{ n } { '&' if r else '' }{ n };\n" for n, _, r in fields_h )

        # what crosses over: each argument with ITS policy, `errors` as MutList ( the kernel writes to it )
        passed = [ "machine", f"sdot::kernel_form( q, MutList(), { ERRORS_VAR_NAME } )" ]
        passed += [ f"sdot::kernel_form( q, { n }_io, { n } )" for n in names ]

        # `TF`: the scalar of the call's reals ( what `RealTensor` produces when nothing is
        # specified, hence `loom.resolved_dtype()` ). A body writes it without having to derive it from a view.
        # `cpp_name` gives the ALIAS `TF` as long as the size is left to the driver; here we want
        # the resolved type, otherwise we would write `using TF = TF;`.
        from . import framework_defaults
        tf = ( "\n/// the real scalar of this call ( the default real type )\n"
               f"using TF = { framework_defaults.ftype().cpp_name };\n" )

        args_struct = ( tf +
            f"\n// what crosses over to the kernel ( see `FfiCode` )\n"
            f"template<{ tp_k }>\nstruct { kargs } {{\n{ decl_k }}};\n"
            f"\n// the arguments of this call, assembled, host side\n"
            f"template<{ tp_h }>\nstruct { hargs } {{\n{ decl_h }\n"
            f"    auto kernel_form( auto &&q, auto ) const {{\n"
            f"        return { kargs }{{ " + ", ".join( passed ) + " };\n    }\n};\n" )

        body = ( f"    { hargs } args{{ " + ", ".join( e for _, e, _ in fields_h ) + " };\n" ) + body
    body = grads_decl + body + grads_check

    if scratch:
        queue_decl += "\n    " + device.cpp_scratch_decl()
        # the WHY is lost along the way: `ScratchAllocator::Allocate` emits the reason into a
        # `DiagnosticEngine` that `Handler::Call` only consults on a DECODING failure, and returns
        # `nullopt` without it. The message is therefore `Scratch`'s: the size refused, what the call
        # had taken, and what the body said of itself ( `scratch.why` ).
        body += ( '\n        if ( loom_alloc.failed )\n'
                  '            return ffi::Error( ffi::ErrorCode::kResourceExhausted, loom_alloc.refusal_message() );' )
    scratch_open, after_body = _scratch_loop( ca, scratch_nodes )
    decls = [ scratch_open ] + decls if scratch_open else decls

    from ..tensor.AbstractAxis import AbstractAxis
    from ..tensor.AbstractAxis import AbstractAxis
    shared = raw_ffi_enabled()
    text = _CALL_TEMPLATE.format(
        queue_decl    = queue_decl,
        queue_include = device.cpp_queue_include,
        queue_type    = device.cpp_queue_type,
        preamble      = grads_struct + args_struct + code.preamble_for( ca ),
        extra_includes = "".join( f'#include "{ inc }"\n' for inc in includes ),
        axis_includes = "".join( f'#include "{ AbstractAxis.cpp_shared_header( n ) }"\n'
                                 for n in ca.axis_names ),
        params        = ", ".join( params ),
        batch_indices = _batch_indices_decl( ca ),
        decls         = "\n".join( decls ),
        seeds         = "\n".join( s for s in seeds if s ),
        body          = body,
        after_body    = after_body,
        binds         = binds,
        support_defines = '#define LOOM_CUDA_SUPPORT_UNIT 1\n' if cuda_support else '',
        ffi_include   = '#include <loom/support/ffi_body.h>' if shared else '#include "xla/ffi/api/ffi.h"',
        ffi_namespace = "loom_raw" if shared else "xla::ffi",
        entry         = _body_export( inputs, outputs, attrs, device, scratch ) if shared else _ENTRY_TYPED.format( binds = binds ),
    )
    # the external libraries the kernel asks for ( `FfiCode( externals = ... )` ): a first line of the source, so they are part of its
    # name, of its catalogue key and of the render cache, and the compile step reads them from the text it compiles
    from ..compilation.externals import externals_marker
    marker = externals_marker( getattr( code, "externals", () ) )
    if not shared:
        return marker + text, inputs, outputs, attrs, tuple( sources ), None
    import hashlib
    symbol = "loom_body_" + hashlib.sha256( text.encode() ).hexdigest()[ :20 ]
    return marker + _entry_stub( symbol, inputs, outputs, attrs, raw_frame, bool( stream_param ) ), inputs, outputs, attrs, tuple( sources ), ( text, symbol )


def _scratch_loop( ca, scratch_nodes ):
    """`( opening, closing )` of what runs the body on the SCRATCH buffers -- empty strings for a call that has none.

    The buffers of the `loom.scratch` arguments are the handler's, taken from the call's allocator ( `kernels/ScratchBuffer.h` ),
    with the extents of `cpp_scratch_dims`: the capacities of the scratch counts start at what Python gave ( `max_<count>` ) and
    live in `loom_scratch_caps`. The body runs in a loop: after a run, the overflows of those counts ( read back from the error
    buffer ) grow them, the buffers are replaced -- the old ones given back -- and the body runs again, from the declarations on (
    the outputs seeded again, the error buffer zeroed). In the call: under a `jit` as eagerly. What overflows that is not the
    scratch's ( an output's capacity ) stays in the error buffer, for Python."""
    if not scratch_nodes:
        return "", ""
    counts = ca.scratch_counts
    caps = ", ".join( f"SI( { n._jax_attr_name() } )" for n in counts ) or "SI( 0 )"
    ids = ", ".join( f"SI( { n.error_id } )" for n in counts ) or "SI( -1 )"
    lines = [ "    // the buffers of the scratch, the handler's ( `FfiSource._scratch_loop` ): the body runs again on larger ones when they overflow",
              f"    SI loom_scratch_caps[ { max( len( counts ), 1 ) } ] = {{ { caps } }};",
              f"    const SI loom_scratch_ids[ { max( len( counts ), 1 ) } ] = {{ { ids } }};" ]
    lines += [ f"    { n.cpp_scratch_type() } { n.ffi_name };" for n in scratch_nodes ]
    lines += [ "    for ( int loom_run = 0; ; ++loom_run ) {" ]
    lines += [ f"    { n.ffi_name } = scratch_buffer( loom_alloc, { n.ffi_name }, {{ { ', '.join( n.cpp_scratch_dims() ) } }} );"
               for n in scratch_nodes ]
    lines += [ "    if ( loom_alloc.failed )",
               "        return ffi::Error( ffi::ErrorCode::kResourceExhausted, loom_alloc.refusal_message() );" ]
    opening = "\n".join( lines )
    if counts:
        closing = ( f"    if ( loom_run >= 24 || ! grow_scratch_capacities( queue, { ca.errors.jax_data_ptr() }, { ca.errors.jax_dim( 0 ) }, "
                    f"loom_scratch_ids, loom_scratch_caps, { len( counts ) } ) )\n"
                    "        break;\n    }" )
    else:
        closing = "    break;\n    }"
    return opening, closing


def _c_string( text ):
    return text.replace( "\\", "\\\\" ).replace( '"', '\\"' )


def _computed_grads( code ):
    """`( struct, declaration, check )` -- the C++ of `computed_grads` for an ADJOINT, or three
    empty strings for a forward.

    One `bool` per pair ( output, input ) of differentiable leaves, `false` until the body says it
    computes that derivative. The check runs once the body returned: every pair THIS variant is asked
    for ( `grad_pair_is_asked`, a fact of the types ) must have been set, otherwise the call fails
    with the list of what is missing -- a gradient without one of its terms is wrong, silently.

    TWO VIEWS OF THE SAME FLAGS:

      * NESTED, where they live: `computed_grads.from_<output>.<input>.<member>`, the output flattened
        by `_`, the input following its aggregates. It is what lets a piece of C++ that only knows
        ITS aggregate set its own flags: `dist.set_computed_grads( computed_grads.from_res.distribution )`
        writes `flags.values = true` with its own member names, whatever the call named it. Every
        level has `set_all( bool = true )`.
      * FLAT, for the simple cases: `computed_grads.<input>_from_<output>`, a reference to the nested
        flag."""
    pairs = getattr( code, "computed_grads", None )
    if pairs is None:
        return "", "", ""
    struct_name = code.cpp_base_name() + "_computed_grads"

    # the tree: { "from_<output>": { input level: ... { leaf: None } } }
    tree, nested_of = {}, {}
    for field, out_name, in_name, _, _ in pairs:
        path = [ "from_" + out_name.replace( ".", "_" ) ] + in_name.split( "." )
        if "set_all" in path:
            raise ValueError( f"computed_grads: `{ in_name }` / `{ out_name }` -- `set_all` is reserved" )
        node = tree
        for level in path[ :-1 ]:
            node = node.setdefault( level, {} )
            if node is None:
                raise ValueError( f"computed_grads: `{ '.'.join( path ) }` is both a flag and a level" )
        if node.get( path[ -1 ], None ) is not None:
            raise ValueError( f"computed_grads: `{ '.'.join( path ) }` is both a flag and a level" )
        node[ path[ -1 ] ] = None
        nested_of[ field ] = ".".join( path )

    def members( node, indent ):
        pad = " " * indent
        out = ""
        for name, sub in node.items():
            if sub is None:
                out += f"{ pad }bool { name } = false;\n"
            else:
                out += f"{ pad }struct {{\n{ members( sub, indent + 4 ) }{ pad }}} { name };\n"
        calls = " ".join( f"{ n }{ '' if sub is None else '.set_all( v )' }{ ' = v' if sub is None else '' };"
                          for n, sub in node.items() )
        return out + f"{ pad }void set_all( bool v = true ) {{ { calls } }}\n"

    flat = "".join( f"    bool &{ f } = { nested_of[ f ] }; ///< d { o } / d { i }\n"
                    for f, o, i, _, _ in pairs )
    struct = ( "#include <loom/support/computed_grads.h>\n"
               "\n// the derivatives this adjoint vouches for, one flag per pair ( see `Kernels.computed_grads` )\n"
               f"struct { struct_name } {{\n{ members( tree, 4 ) }"
               "\n    // the flat names: references to the flags above\n"
               f"{ flat }"
               f"\n    { struct_name }() {{}}\n"
               f"    { struct_name }( const { struct_name } & ) = delete; ///< the flat names refer to OUR flags\n"
               "};\n" )
    decl = f"    { struct_name } computed_grads;\n"
    tests = "".join(
        f"            if constexpr ( grad_pair_is_asked<decltype( { oc } ), decltype( { ic } )>() )\n"
        f"                if ( ! computed_grads.{ nested_of[ f ] } )\n"
        f'                    missing += "\\n    d { o } / d { i }  ( computed_grads.{ nested_of[ f ] } )";\n'
        for f, o, i, oc, ic in pairs )
    call_name = code.name[ : -len( "_bwd" ) ] if code.name.endswith( "_bwd" ) else code.name
    message = ( f"loom.ffi_call( '{ _c_string( call_name ) }' ): the backward does not say it computes these derivatives, "
                "which this differentiation needs -- the gradient would miss their terms. Set the flags "
                "( `args.computed_grads.from_<output>.<input> = true`, or the `computed_grads` hook of a "
                "`per_item` body ) where the derivative is computed:" )
    check = ( "\n        {\n"
              "            std::string missing;\n"
              f"{ tests }"
              "            if ( ! missing.empty() )\n"
              f'                return ffi::Error( ffi::ErrorCode::kFailedPrecondition, "{ message }" + missing );\n'
              "        }" )
    return struct, decl, check


def _resolve_source( path ):
    """A kernel source, as given (`sdot/density/gaussians.cpp`, like an include) or absolute."""
    from ..compilation import include_roots
    from ..compilation.generated_headers import include_root
    p = Path( path )
    if p.is_absolute():
        return p
    for root in [ *include_roots(), include_root() ]:
        if ( Path( root ) / p ).is_file():
            return Path( root ) / p
    raise FileNotFoundError( f"kernel source `{ path }` not found under the C++ source roots" )


