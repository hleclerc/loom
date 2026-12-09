"""The FORM of a call, read off its arguments WITHOUT analysing it: what a call plan is keyed on ( `CallPlan`, `JaxCallPlan` ).

`CallArgsAnalysis` lowers every argument into a `CallArg` -- a tensor, a count, an aggregate walked field by field -- and that
costs, on a call of fifty tensors, more than the kernel. A call of the same form as an earlier one lowers to the same tree, so
the tree need not be built again: what is needed is a cheap, exact test that the form is the same. `form` walks the arguments
the way the analysis does ( the same dispatch as `CallArgsAnalysis.make_CallArg`, the same paths ) and gathers, for every
leaf, what the lowering reads of it:

    a tensor          its class, dtype, storage ( the class, the buffer's shape / dtype / device, the layout ), its axes ( the
                      affine extents, the counts they name numbered by identity, a compile-time count's value ), and for an
                      output the extents it is allocated with ( the capacities, evaluated as the analysis does )
    a count           whether it holds a value, the value Python knows ( it crosses as an attribute ), whether a kernel wrote
                      it, its buffer's form, its capacity
    a raw value       the form of the framework array ( shape, dtype, device )
    an int, a `Ct`    its value ( an FFI attribute, or a type )
    an aggregate      its class, then its fields; and when its class asks for units ( `ffi_units` ), its other plain fields,
                      which such a hook may read

with the leaves themselves, by path: a replayed call reads its inputs and writes its outputs there. It FAILS CLOSED: an argument
it does not know ( another `make_CallArg`, a Python float, a tracer ) gives no form, and the call is analysed as before.
"""
import numpy

from ..util.Aggregate import Aggregate, get_attribute
from ..util.annotations import annotations
from ..tensor.Tensor import Tensor
from ..tensor.ShapeVar import ShapeVar
from ..tensor.CtShapeVar import CtShapeVar
from ..tensor.AbstractAxis import AbstractAxis, AxisId
from ..tensor.Affine import Affine
from .CallArgsAnalysis import CallArgsAnalysis


class NoForm( Exception ):
    """Raised while walking: an argument a plan cannot describe."""


def _func( cls ):
    m = getattr( cls, "make_CallArg", None )
    return getattr( m, "__func__", m )


_TENSOR_LOWERING = _func( Tensor )
_COUNT_LOWERING = _func( ShapeVar )
_CT_LOWERING = _func( CtShapeVar )
_AXIS_LOWERING = _func( AbstractAxis )

_SCALARS = ( type( None ), bool, int, str )

# class -> its fields ( `annotations` walks the MRO: once per class )
_fields: dict = {}


def form( data, output_paths, scratch_paths, input_exceptions, capacities, output_exceptions, array_form = None ):
    """`( parts, leaves )`: the form of the call whose lowered arguments are `data` ( `lower_args`'s ), a hashable tuple, and
    `{ path: object }` for every leaf -- or `None` when an argument cannot be described. `array_form( x )`: the form of a
    framework array read in place, `None` for anything else ( the driver's: `PointerAdapter.signature` ); Jax's and numpy's
    by default."""
    try:
        walk = _Walk( data, output_paths, scratch_paths, input_exceptions, capacities, output_exceptions )
        if array_form is not None:
            walk.array_form = array_form
        return walk.run()
    except NoForm:
        return None


def array_form( x ):
    """The form of a raw framework array read in place: jax ( concrete ) and numpy; `None` for anything else."""
    t = type( x )
    if t is numpy.ndarray:
        return ( "np", x.dtype.str, x.shape, x.strides )
    mod = t.__module__
    if mod.startswith( ( "jax", "jaxlib" ) ):
        import jax
        if isinstance( x, jax.core.Tracer ) or not isinstance( x, jax.Array ):
            return None
        try:
            device = x.device
        except Exception:                       # ( an array over several devices: not a call of ours to replay )
            return None
        return ( "jax", str( x.dtype ), x.shape, x.weak_type, device, x.committed )
    return None


class _Walk:
    def __init__( self, data, output_paths, scratch_paths, input_exceptions, capacities, output_exceptions ):
        self.data = data
        self.output_paths = tuple( output_paths )
        self.scratch_paths = tuple( scratch_paths )
        self.input_exceptions = tuple( input_exceptions )
        self.output_exceptions = tuple( output_exceptions )
        self.given = capacities
        self.parts = [ self.output_paths, self.scratch_paths, self.input_exceptions, self.output_exceptions,
                       tuple( ( k, int( v ) ) for k, v in capacities.items() ) ]
        self.leaves = {}
        self.array_form = array_form
        self.ids = {}
        self.axes = {}
        # what `CallArgsAnalysis.capacity_of` reads of its analysis: the given capacities, by count
        self.capacities = None

    def run( self ):
        for path, inst in self.data.items():
            self.value( path, inst )
        return tuple( self.parts ), self.leaves

    def num( self, obj ):
        return self.ids.setdefault( id( obj ), len( self.ids ) )

    # -- what `CallArgsAnalysis` decides by path ------------------------------------------------------------------------
    def is_output( self, path, has_value ):
        """`CallArgsAnalysis.io_category`, as a boolean: is `path` written by the call."""
        for e in self.input_exceptions:
            if path == e or path.startswith( e + "." ):
                return False
        for e in self.output_exceptions:
            if path == e or path.startswith( e + "." ):
                return False
        for p in self.output_paths:
            if path == p or path.startswith( p + "." ):
                return True
        return False

    def capacity_of( self, shape_var, path ):
        if self.capacities is None:
            self.capacities = {}
            for p, c in self.given.items():
                self.capacities[ CallArgsAnalysis._attribute_at( self.data, p ) ] = int( c )
        return CallArgsAnalysis.capacity_of( self, shape_var, path )

    # -- the walk ( `CallArgsAnalysis.make_CallArg` ) ----------------------------------------------------------------------
    def value( self, path, inst ):
        lowering = _func( type( inst ) )
        if lowering is not None:
            if lowering is _TENSOR_LOWERING:
                return self.tensor( path, inst )
            if lowering is _COUNT_LOWERING:
                return self.count( path, inst )
            if lowering is _CT_LOWERING:
                self.parts.append( ( path, "ct", int( inst.raw ) ) )
                return
            if lowering is _AXIS_LOWERING:
                self.parts.append( ( path, "axis", self.sig( inst ) ) )
                return
            raise NoForm( path )
        if isinstance( inst, int ):
            self.parts.append( ( path, "int", int( inst ) ) )
            return
        f = self.array_form( inst )
        if f is not None:
            self.leaves[ path ] = inst
            self.parts.append( ( path, "raw", f ) )
            return
        if isinstance( inst, Aggregate ):
            return self.aggregate( path, inst )
        raise NoForm( path )

    def aggregate( self, path, inst ):
        cls = type( inst )
        if inst.batch_axes:
            raise NoForm( path )
        fields = _fields.get( cls )
        if fields is None:
            fields = _fields[ cls ] = tuple( annotations( cls ) )
        extra = ()
        if getattr( cls, "ffi_units", None ) is not None:
            # what the hook may read off the object besides its fields ( `_units_for_sweep` ): its plain fields
            extra = tuple( ( k, v ) for k, v in vars( inst ).items()
                           if k not in fields and ( type( v ) in _SCALARS or type( v ) is float ) )
        self.parts.append( ( path, "agg", cls, self.num( inst ), extra ) )
        for name in fields:
            self.value( f"{ path }.{ name }", get_attribute( name, inst ) )

    def tensor( self, path, inst ):
        storage = inst.storage
        has_value = storage.buffer is not None
        out_shape = None
        if self.is_output( path, has_value ):
            try:
                out_shape = tuple( int( s ) for axis in inst.axes
                                   for s in axis.capacity_list( lambda sv: self.capacity_of( sv, path ) ) )
            except ValueError:
                raise NoForm( path )
        self.leaves[ path ] = inst
        self.parts.append( ( path, "T", type( inst ), inst.dtype.cpp_name, str( inst.dtype ), inst._dtype_pinned, str( inst.device ),
                             self.storage( storage ), has_value, tuple( [ self.sig( a ) for a in inst.axes ] ), out_shape,
                             getattr( inst, "item_alignment_bytes", 0 ) ) )

    def storage( self, storage ):
        res = [ type( storage ) ]
        for k, v in vars( storage ).items():
            if k == "raw":
                if v is None:
                    res.append( None )
                    continue
                f = self.array_form( v )
                if f is None:
                    if isinstance( v, numpy.generic ) or type( v ) in ( bool, int, float ):
                        f = ( "scalar", repr( v ) )
                    else:
                        raise NoForm( "storage" )
                res.append( f )
            else:
                res.append( ( k, self.sig( v ) ) )
        return tuple( res )

    def count( self, path, inst ):
        raw = inst.raw
        has_value = raw is not None
        static = inst.static_count()
        written = inst.is_kernel_written()
        if has_value and not isinstance( raw, ( int, numpy.integer ) ):
            # a count known to the host is a numpy value whatever the framework: its form is numpy's
            raw_form = self.array_form( raw ) if type( raw ) is not numpy.ndarray else array_form( raw )
            if raw_form is None and not isinstance( raw, numpy.generic ):
                raise NoForm( path )
        else:
            raw_form = None
        try:
            shape = tuple( int( s ) for axis in inst.dep_axes
                           for s in axis.capacity_list( lambda sv: self.capacity_of( sv, path ) ) )
        except ValueError:
            raise NoForm( path )
        try:
            bound = self.capacity_of( inst, path )
        except ValueError:
            bound = -1
        batch = tuple( ( a.name, int( a.max ) ) for a in inst.batch_axes ) if inst.batch_axes else ()
        self.leaves[ path ] = inst
        self.parts.append( ( path, "S", type( inst ), self.num( inst ), has_value, static, written, raw_form, shape, bound, batch,
                             self.is_output( path, has_value ) ) )

    # -- the declarations: axes, their extents, the counts they name ---------------------------------------------------
    def sig( self, v ):
        t = type( v )
        if t in _SCALARS:
            return v
        if t is float:
            return ( "f", repr( v ) )
        if t is Affine:
            return ( "aff", v.offset, tuple( [ ( self.symbol( s ), c ) for s, c in v.coeffs.items() ] ) )
        if t is AxisId:
            return ( "id", self.num( v ), v.name )
        if t is tuple or t is list:
            return ( t.__name__, tuple( [ self.sig( x ) for x in v ] ) )
        if t is dict:
            return ( "d", tuple( [ ( self.sig( k ), self.sig( x ) ) for k, x in v.items() ] ) )
        if isinstance( v, ShapeVar ):
            return self.symbol( v )
        if isinstance( v, AbstractAxis ):
            # ( an axis is shared by many tensors of a call: described once per walk )
            res = self.axes.get( id( v ) )
            if res is None:
                res = self.axes[ id( v ) ] = ( t, self.num( v ), tuple( [ ( k, self.sig( x ) ) for k, x in vars( v ).items() ] ) )
            return res
        if isinstance( v, numpy.ndarray ):
            return ( "a", v.dtype.str, v.shape, v.tobytes() )
        if isinstance( v, numpy.generic ):
            return self.sig( v.item() )
        key = getattr( v, "render_key", None )
        if key is not None:
            return key()
        if hasattr( v, "__dict__" ) and t.__module__.startswith( "loom.tensor" ):
            return ( t, tuple( [ ( k, self.sig( x ) ) for k, x in vars( v ).items() ] ) )
        raise NoForm( repr( t ) )

    def symbol( self, sv ):
        """a count named by an extent: by identity -- and by value when it is in the type ( a `CtShapeVar` )"""
        if isinstance( sv, CtShapeVar ):
            return ( "ct", self.num( sv ), int( sv.raw ) )
        return ( "sv", self.num( sv ), type( sv ) )
