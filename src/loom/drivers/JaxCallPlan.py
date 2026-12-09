"""A Jax call REPLAYED: the call plan of `CallPlan`, for the Jax driver, on aggregates as well as on raw arrays.

An EAGER call only -- no tracer among what it reads, no `loom.jit` being traced: under a `jit`, a `vmap` or a `shard_map`
the call is part of a program Jax traces once, and nothing changes there. The first eager call of a form ( `CallForm.form`:
the arguments, aggregates walked field by field ) is analysed as before; when it went through without growing anything, what
the next calls of that form need is kept:

    the target           the registered XLA FFI handler, and the `ffi_call` made on it ( its output specs )
    the inputs           which leaf goes in which FFI slot, and how it is read ( a tensor's buffer, a raw array, a count )
    the outputs          which leaf receives each result, and how ( a tensor and its layout, a count and its shape )
    the attributes       the integers of the frame ( capacities and counts: functions of the form )

and a call of that form then reads its leaves, launches, writes back: no `CallArgsAnalysis`, no rendering. A plan is only kept
when replaying it is EXACTLY what the analysis does ( `_build` ): no count can overflow ( no capacity can grow ), nothing is
scratch, nothing is batched, every input is a leaf's own value. The error buffer is read back as the analysed call reads it:
a failure record raises, any other record sends the call the long way. `LOOM_CALL_PLAN=0` turns it off;
`LOOM_VERIFY_CALL_PLAN=1` analyses every replayed call again, before it runs, and compares.
"""
import jax
import numpy

from .. import env
from ..tensor.Dtype import Dtype
from ..tensor.host import to_host
from . import CallPlan, framework_defaults
from .CallArg_Errors import KernelFailure, failure_message
from .CallForm import form

# how the eager calls went: replayed, analysed and kept, analysed with no plan ( a form a plan cannot describe, or not exact )
stats = { "replayed": 0, "recorded": 0, "not_replayable": 0, "no_form": 0 }
if env.flag( "CALL_PLAN_STATS", False ):
    import atexit
    atexit.register( lambda: print( "JaxCallPlan.stats", stats, flush = True ) )


def find( name, kernels, data, lowering, device, nb_items, batch_alignment, has_dynamic_capacity, failures ):
    """`( key, plan, leaves )` of an eager call about to be made: `plan` a `_Plan` to replay, `None` ( not replayed: analysed )
    or `False` ( a form never seen: analysed, then `record`ed under `key` )."""
    if not CallPlan.enabled():
        return None, None, None
    from . import JaxWatch
    if JaxWatch.active() is not None:
        return None, None, None
    output_paths, scratch_paths, input_exceptions, capacities, groups, output_exceptions = lowering
    walked = form( data, output_paths, scratch_paths, input_exceptions, capacities, output_exceptions )
    if walked is None:
        stats[ "no_form" ] += 1
        return None, None, None
    parts, leaves = walked
    settings = ( "jax", bool( jax.config.jax_enable_x64 ), nb_items, batch_alignment, bool( has_dynamic_capacity ),
                 tuple( sorted( ( failures or {} ).items() ) ), str( framework_defaults.ftype() ), str( framework_defaults.itype() ) )
    head = CallPlan.head_of( name, kernels, device, settings, groups )
    if head is None:
        stats[ "no_form" ] += 1
        return None, None, None
    key = ( name, head, parts )
    try:
        hash( key )
    except TypeError:
        return None, None, None
    return key, CallPlan.lookup( key ), leaves


def replay( plan, leaves, device, code, analyse ):
    """Run `plan` on `leaves`: `True` when the call is done, `False` when the error buffer says something only the analysis
    can act on ( the caller then takes the long way ). `analyse()`: a fresh analysis of the call, made only to check the plan
    ( `LOOM_VERIFY_CALL_PLAN=1` ), before anything is written."""
    if plan.desc is not None:
        _verify( plan, code, analyse(), leaves, device )
    stats[ "replayed" ] += 1
    return plan.run( leaves, device )


def record( key, code, ca, leaves, device, prefix, failures ):
    """Keep what the call that has just run under `key` derived, if it can be replayed."""
    plan = _build( code, ca, leaves, device, prefix, failures )
    stats[ "recorded" if plan is not None else "not_replayable" ] += 1
    CallPlan.store( key, plan )
    return plan


class _Plan:
    __slots__ = ( "fn", "ins", "outs", "attrs", "errors_ret", "call_name", "failures", "desc" )

    def run( self, leaves, device ):
        from .JaxFfi import _for_xla
        target = device.driver_version
        arrays = []
        for kind, path, extra in self.ins:
            leaf = leaves[ path ]
            if kind == "T":
                x = leaf.storage.buffer
            elif kind == "R":
                x = leaf
            elif kind == "S":
                x = framework_defaults.array( leaf.raw, dtype = Dtype.si( 32 ) ).reshape( extra )
            if kind != "S" and extra:                   # ( already where the kernel runs: what `device_put` would hand back )
                arrays.append( x )
            else:
                arrays.append( jax.device_put( _for_xla( x ), target ) )
        results = self.fn( *arrays, **self.attrs )
        results = list( results ) if isinstance( results, ( list, tuple ) ) else [ results ]
        if self.errors_ret >= 0:
            raw = to_host( results[ self.errors_ret ] )
            nb = int( raw[ 0 ] )
            if nb:
                records = [ tuple( int( v ) for v in raw[ 1 + 3 * i : 4 + 3 * i ] ) for i in range( min( nb, ( len( raw ) - 1 ) // 3 ) ) ]
                message = failure_message( self.call_name, records, self.failures )
                if message is not None:
                    raise KernelFailure( message )
                return False
        from .JaxOperations import varying
        for ( kind, path, extra ), array in zip( self.outs, results ):
            if kind == "T":
                leaves[ path ].set_raw( varying( array ), layout = extra )
            elif kind == "S":
                leaves[ path ].set_count( varying( array ).reshape( extra ) )
        return True


def _describe( code, ca, leaves, device ):
    """What a plan holds of the analysis `ca`, as plain values: `( ins, outs, specs, attrs, source )`, or `None` when the
    call cannot be replayed exactly."""
    from .CallArg_Errors import CallArg_Errors
    from .CallArg_ShapeVar import CallArg_ShapeVar
    from .CallArg_Tensor import CallArg_Tensor
    from .FfiSource import _render_call
    if ca.error_vars or ca.scratch_buffers or ca.batch_axes or ca.declared_batch_size:
        return None
    ins, outs = [], []
    for b in ca.tensors:
        t = type( b )
        if b.io_category.is_input:
            leaf = leaves.get( getattr( b, "path", None ) )
            if leaf is None:
                return None
            if t is CallArg_Tensor and leaf is b.inst:
                ins.append( ( "T", b.path, _in_place( leaf.storage.buffer, device ) ) )
            elif t is CallArg_Tensor and leaf is b.jax_input_array():
                ins.append( ( "R", b.path, _in_place( leaf, device ) ) )          # a raw array of the caller's, read as it is
            elif t is CallArg_ShapeVar and leaf is b.inst:
                ins.append( ( "S", b.path, tuple( int( s ) for s in b._jax_buffer_shape() ) ) )
            else:
                return None
        else:
            if t is CallArg_Errors:
                outs.append( ( "E", None, None ) )
                continue
            leaf = leaves.get( getattr( b, "path", None ) )
            if t is CallArg_Tensor and leaf is b.inst:
                outs.append( ( "T", b.path, None if b.layout.is_identity else b.layout ) )
            elif t is CallArg_ShapeVar and leaf is b.inst:
                outs.append( ( "S", b.path, tuple( int( s ) for s in b.shape ) ) )
            else:
                return None
    source, _, outputs, attrs, sources, headers = _render_call( code, ca, device, raw = True )
    specs = tuple( ( tuple( s.shape ), str( s.dtype ) ) for s in ( b.jax_out_spec() for b in outputs ) )
    attrs = tuple( ( n, int( v ) ) for n, _, v in attrs )
    return tuple( ins ), tuple( outs ), specs, attrs, ( source, sources, headers )


def _in_place( x, device ):
    """is `x` a concrete Jax array committed to the device of the call -- what `device_put` hands back as it is? ( the form of
    the call holds the device and the commitment of each buffer: true of this call, true of every call of its form )"""
    return ( isinstance( x, jax.Array ) and not isinstance( x, jax.core.Tracer ) and x.committed
             and x.device == device.driver_version and framework_defaults.framework_name_of( x ) == "jax" )


def _build( code, ca, leaves, device, prefix, failures ):
    """The plan of the call `ca` has just described, or `None` when replaying it would not be exactly what the analysis does."""
    from ..compilation import cache_journal
    from ..devices import hardware
    from .CallArg_Errors import CallArg_Errors
    from .FfiSource import call_signature
    from .JaxFfi import compile_and_register
    desc = _describe( code, ca, leaves, device )
    if desc is None:
        return None
    ins, outs, _, attrs, ( source, sources, headers ) = desc
    with hardware.masked( hardware.kernel_mask() ):
        with cache_journal.declaring( getattr( code, "python_files", () ) ):
            target = compile_and_register( source, device, prefix, sources, code_name = code.name, signature = call_signature( ca ),
                                           headers = headers )
    outputs = [ t for t in ca.tensors if t.io_category.is_output ]
    plan = _Plan()
    plan.fn = jax.ffi.ffi_call( target, [ b.jax_out_spec() for b in outputs ] )
    plan.ins, plan.outs = ins, outs
    plan.attrs = { n: numpy.int64( v ) for n, v in attrs }
    plan.errors_ret = next( ( i for i, b in enumerate( outputs ) if type( b ) is CallArg_Errors ), -1 )
    plan.call_name, plan.failures = ca.errors.call_name, dict( failures or {} )
    plan.desc = desc if env.flag( "VERIFY_CALL_PLAN" ) else None
    return plan


def _verify( plan, code, ca, leaves, device ):
    """`LOOM_VERIFY_CALL_PLAN=1`: the call about to be replayed under `plan`, analysed again, describes what the plan holds."""
    def norm( desc ):
        if desc is None:
            return None
        from .render_key import plain
        ins, outs, *rest = desc
        return ( ins, tuple( ( k, p, plain( x ) ) for k, p, x in outs ), *rest )
    if norm( _describe( code, ca, leaves, device ) ) != norm( plan.desc ):
        raise AssertionError( f"loom: the call plan of `{ code.name }` differs from the analysis of the call ( its key misses something )" )
