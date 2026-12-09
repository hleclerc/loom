import os
import sys
from errand import has_tag

# An EAGER Jax call of a form already analysed is REPLAYED ( `drivers/JaxCallPlan.py` ), aggregates included; a traced one is
# not ( a `jit`, a `vmap`: the call is part of what Jax traces ).
if not has_tag( "driver=jax" ):
    sys.exit( 0 )

# every replay is analysed again and compared with its plan: what these tests check, beyond the values
os.environ[ "LOOM_VERIFY_CALL_PLAN" ] = "1"

import numpy
import jax
import jax.numpy as jnp
import loom
from loom import Aggregate, Axis, CtShapeVar, RealTensor, ShapeVar
from loom.compilation.FfiCode import FfiCode
from loom.drivers import JaxCallPlan
from loom.testing import host
from errand import test


class Points( Aggregate ):
    values : RealTensor[ "num", "dim" ]

    num    : Axis[ "nb" ]
    dim    : Axis[ "nb_dims" ]

    nb     : ShapeVar          # read off the values, known to the host: crosses by value
    nb_dims: CtShapeVar


WEIGH = FfiCode.per_item( code = """
    for ( SI i = 0; i < SI( inputs.pts.nb ); ++i )
        outputs.res( num = i ) = inputs.pts.values( num = i, dim = 0 ) + 10 * inputs.pts.values( num = i, dim = 1 ) + inputs.shift;
""" )


def _points( values ):
    pts = Points( nb_dims = 2 )
    pts.values = jnp.asarray( values, dtype = jnp.float64 )
    return pts


def _weigh( pts, shift = 0 ):
    res = RealTensor[ pts.num ]()
    loom.ffi_call( "test_jax_call_plan_weigh", WEIGH, pts = pts, shift = shift, res = loom.out( res ), has_dynamic_capacity = False )
    return host( res.value ).tolist()


def _expected( values, shift = 0 ):
    v = numpy.asarray( values, dtype = numpy.float64 )
    return ( v[ :, 0 ] + 10 * v[ :, 1 ] + shift ).tolist()


def _stats():
    return dict( JaxCallPlan.stats )


def _delta( before ):
    return { k: v - before[ k ] for k, v in JaxCallPlan.stats.items() if v != before[ k ] }


if test( "an_aggregate_call_of_a_known_form_is_replayed" ):
    a = numpy.arange( 6.0 ).reshape( 3, 2 )
    before = _stats()
    assert _weigh( _points( a ) ) == _expected( a )
    assert _delta( before ) == { "recorded": 1 }, _delta( before )
    # other values, other objects, same form: the plan, and what it writes goes to the tensor of THIS call
    before = _stats()
    assert _weigh( _points( -a ) ) == _expected( -a )
    assert _delta( before ) == { "replayed": 1 }, _delta( before )


if test( "another_form_is_analysed_again" ):
    a = numpy.arange( 8.0 ).reshape( 4, 2 )
    _weigh( _points( a ) )
    # another count ( it crosses by value ), another attribute: each its own plan, never the plan of another form
    before = _stats()
    b = numpy.arange( 10.0 ).reshape( 5, 2 )
    assert _weigh( _points( b ) ) == _expected( b )
    assert _weigh( _points( a ), shift = 3 ) == _expected( a, 3 )
    assert _delta( before ) == { "recorded": 2 }, _delta( before )
    before = _stats()
    assert _weigh( _points( 2 * b ) ) == _expected( 2 * b )
    assert _weigh( _points( 2 * a ), shift = 3 ) == _expected( 2 * a, 3 )
    assert _delta( before ) == { "replayed": 2 }, _delta( before )


if test( "a_traced_call_is_not_replayed" ):
    a = numpy.arange( 6.0 ).reshape( 3, 2 )
    _weigh( _points( a ) )
    _weigh( _points( a ) )

    @jax.jit
    def traced( values ):
        pts = Points( nb_dims = 2 )
        pts.values = values
        res = RealTensor[ pts.num ]()
        loom.ffi_call( "test_jax_call_plan_weigh", WEIGH, pts = pts, shift = 0, res = loom.out( res ), has_dynamic_capacity = False )
        return res.raw

    before = _stats()
    assert host( traced( jnp.asarray( 3 * a ) ) ).tolist() == _expected( 3 * a )
    assert _delta( before ).get( "replayed", 0 ) == 0, _delta( before )


if test( "a_raw_array_is_replayed_as_it_is" ):
    kernel = FfiCode( code = """
        namespace {
            struct AddShift {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    args.outputs.res( coords ) = args.inputs.x( coords ) + args.inputs.shift;
                }
            };

            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                queue.run_parallel( AddShift(), args.outputs.res.domain(), args, batch_axes );
            }
        }
    """ )

    def shift( x ):
        res = RealTensor.like( x )
        loom.ffi_call( "test_jax_call_plan_raw", kernel, x = x, shift = 10, res = loom.out( res ), has_dynamic_capacity = False )
        return host( res.raw ).tolist()

    x = jnp.arange( 6.0 ).reshape( 2, 3 )
    assert shift( x ) == ( numpy.arange( 6.0 ).reshape( 2, 3 ) + 10 ).tolist()
    before = _stats()
    assert shift( -x ) == ( -numpy.arange( 6.0 ).reshape( 2, 3 ) + 10 ).tolist()
    assert _delta( before ) == { "replayed": 1 }, _delta( before )
