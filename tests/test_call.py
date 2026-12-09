import loom
import loom
from loom import CtShapeVar, ShapeVar, Axis, Tensor, Aggregate, RealTensor, IntTensor
from loom.compilation.FfiCode import FfiCode
from errand import test
from loom.testing import need, host

# An `@aggregate` instance is built BEFORE the call and passed as a plain kwarg. Inputs and
# outputs are DISJOINT (as in XLA): a kernel never writes what it reads, so there is no
# aliasing, and no reconciling of two sizes under one name. What looks like a mutation is a
# Python-side rebinding, done by the caller between two calls.
#
# Each attribute of a passed object falls in exactly one category:
#
# * named in `output_attributes` -> an OUTPUT: a fresh buffer, allocated at the capacity this
#   call decided, rebound onto the attribute once the call returns.
# * holds a value -> an INPUT, bound at the size its data actually has.
# * empty and not declared -> UNBOUND: nothing crosses the FFI, and the kernel is not handed a
#   degenerate view to test but a `NoneTensor`, a TYPE with no data (an attribute may simply be
#   optional and unused -- see `partial_init`).
#
# Nothing is returned: outputs are written back onto the instances we were given (the
# aggregate is our own Python object -- Jax only ever sees the tensors inside it).
#
# The io category is not just bookkeeping: it is what `make_available` uses to move a member to
# the device and back. It is a property of the KERNEL, though, not of the data -- chain two
# kernels over one object and they may read and write different parts of it. So the generated
# struct holds none: it is handed a POLICY (`Cell_io`, the same shape, one category per member)
# where `run_parallel` expects a category. This call's own policy comes ready-made as
# `<arg>_io`, but a body may hand another one -- or a plain tag, which then holds for every
# member (`InpList(), cell`). A bare tensor has no members, so a plain tag is all it takes.
#
# A `ShapeVar` holds a COUNT: how many items are used. A kernel reads it or writes it, so it
# lives in a device buffer; under `jit` Python does not know it, and it can therefore never
# size anything (an XLA shape cannot depend on a device value).
#
# What sizes a buffer is a CAPACITY -- and a capacity is NOT state on the object: it is a
# decision about ONE allocation, so it is given to the CALL that allocates. An object only
# ever says what it IS; the call says what it allocates. A capacity already materialized in a
# buffer is read back from it, so a chained call need not restate it.

if test( "basic" ):
    # NB the class is `Cell1`, not `Cell`: a bare `Cell` would match the hand-written
    # `src/cpp/sdot/Cell.h`, and the aggregate would build on THAT struct instead of a generated
    # one. A name with no `sdot/<Name>.h` gets its struct generated whole (see `_emit_full_header`).
    class Cell1( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    # the ctor only prescribes what the cell IS: `nb_dims` is compile-time known (its count is
    # its size). `nb_vertices` has no count yet -- the kernel is what writes it.
    cell = Cell1( nb_dims = 2 )

    # the body runs on a DEVICE, once per item of the call's batch (a single item here: a `vmap`
    # is what will give it axes). `FfiCode` wraps it in a named functor and a
    # `run_parallel` over every argument of the call, on the device's queue (a typedef, since the
    # memory space a pointer lives in is part of its type).
    #
    # An object handed to the kernel is an ARGUMENT of `run_parallel`, not a capture: that is
    # what lets `make_available` retype its pointers into the memory space the kernel reads. It
    # is preceded by its io policy (`cell_io`, generated from what this call does with `cell`),
    # and made available member by member -- an input is not copied back, an output not copied in.
    #
    # `batch_index` is applied to a value exactly like any other index: it is a multi-index of
    # NAMED coordinates (`vmap_0 = i`), so it selects an axis by name -- and a value that is not
    # mapped along that axis ignores it. Unbatched, it is the EMPTY multi-index, and indexing by
    # it is a no-op. Hence one body, batched or not.
    loom.ffi_call(
        "test_call_basic",
        FfiCode.per_item( code = """
        outputs.cell.nb_vertices( batch_index ).set( 1 );
        outputs.cell.vertex_positions( batch_index, dim = 0, num_vertex = 0 ) = 1;
        outputs.cell.vertex_positions( batch_index, dim = 1, num_vertex = 0 ) = 2;
        """ ),
        # the capacity in vertices => `vertex_positions` is allocated as 8x2
        cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 8 } ),
    )

    # the kernel wrote the count, and the count is what makes the tensor read 1x2 -- while the
    # BUFFER it was written into is the 8x2 the call asked for.
    assert cell.nb_vertices.value == 1
    assert cell.vertex_positions.shape == [ 1, 2 ]
    assert cell.vertex_positions.capacity == ( 8, 2 )
    assert cell.vertex_positions.raw.tolist()[ 0 ] == [ 1, 2 ]

    # a `Tensor` needs no wrapper aggregate to be an argument: here it borrows `cell`'s axis,
    # hence `cell`'s ShapeVar. That ShapeVar's capacity is not restated: it is READ BACK from
    # `cell.vertex_positions`, which is allocated 8x2 -- so `res` gets 8 too. `cell` is a
    # read-only input of this second call.
    #
    # `res` is a bare tensor: no members, so no policy either -- a plain tag says it all.
    res = RealTensor[ cell.num_vertex ]()

    loom.ffi_call(
        "test_call_basic_res",
        FfiCode.per_item( code = """
        outputs.res( batch_index, num_vertex = 0 ) = inputs.cell.nb_vertices( batch_index );
        """ ),
        cell = cell,
        res = loom.out( res ),
    )

    # the capacity was not restated, and `res` still got 8: it was read back from the buffer of
    # `cell.vertex_positions`, which the first call allocated.
    assert res.capacity == ( 8, )
    assert res.raw.tolist()[ 0 ] == 1


if test( "partial_init" ):
    # not every declared tensor has to be filled: `vertex_indices` is neither given a value nor
    # declared as an output, so nothing is bound for it. It does not become a degenerate
    # `TensorView` to be tested at runtime -- it lowers to a `NoneTensor`, a distinct TYPE with
    # no data, so the kernel discriminates at COMPILE time (and a `static_assert` can forbid
    # touching it outright).
    class Cell2( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]
        vertex_indices   : IntTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    cell = Cell2( nb_dims = 2 )

    loom.ffi_call(
        "test_partial_init",
        FfiCode.per_item( code = """
        outputs.cell.nb_vertices( batch_index ).set( 1 );
        // a fresh output buffer is NOT guaranteed zero-initialized (see
        // `ProjectedSumOfDiracs::zero_position_grad`'s docstring for the general fact) --
        // write every element the assertion below reads, rather than relying on a
        // leftover-memory default.
        outputs.cell.vertex_positions( batch_index, num_vertex = 0, dim = 0 ) = 1;
        outputs.cell.vertex_positions( batch_index, num_vertex = 0, dim = 1 ) = 0;
        
        static_assert( outputs.cell.vertex_positions.is_valid );
        static_assert( ! outputs.cell.vertex_indices  .is_valid );
        """ ),
        cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 8 } ),
    )

    assert cell.nb_vertices.value == 1
    assert cell.vertex_positions.raw.tolist()[ 0 ] == [ 1, 0 ]

    # nothing was bound for `vertex_indices`, and nothing came back for it either.
    assert cell.vertex_indices.raw is None


if test( "input_exceptions" ):
    # `vertex_positions` holds data by the second call (the first one wrote it), so it would
    # default to an INPUT there -- `input_exceptions` is the symmetric carve-out of
    # `output_attribute_exceptions`: it forces the attribute back to `UNBOUND` regardless, so the
    # kernel sees a `NoneTensor` exactly as if it had never been filled. Nothing crosses the FFI
    # for it, and the underlying data stays untouched (an asserted "this kernel has no business
    # touching it", not a mutation).
    class Cell3( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    cell = Cell3( nb_dims = 2 )

    loom.ffi_call(
        "test_input_exceptions_init",
        FfiCode.per_item( code = """
        outputs.cell.nb_vertices( batch_index ).set( 1 );
        outputs.cell.vertex_positions( batch_index, num_vertex = 0, dim = 0 ) = 1;
        outputs.cell.vertex_positions( batch_index, num_vertex = 0, dim = 1 ) = 2;
        """ ),
        cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 8 } ),
    )

    loom.ffi_call(
        "test_input_exceptions_use",
        FfiCode.per_item( code = """
        static_assert( ! inputs.cell.vertex_positions.is_valid );
        """ ),
        cell = loom.unbound( cell, "vertex_positions" ),
    )

    # the exception only kept the second call from binding it -- the data itself is untouched.
    assert cell.vertex_positions.raw.tolist()[ 0 ] == [ 1, 2 ]


if test( "two_instances" ):
    # the same aggregate, twice in one call, with different compile-time shape vars: `Cell` is
    # generated as a C++ template, instantiated once per argument.
    class Cell3( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    flat = Cell3( nb_dims = 2 )
    volume = Cell3( nb_dims = 3 )

    loom.ffi_call(
        "two_instances",
        FfiCode.per_item( code = """
        // an index applies to a whole aggregate just as well as to one of its members:
        // `f( batch_index ).nb_vertices` and `outputs.flat.nb_vertices( batch_index )` are the
        // same thing. Handy when every member takes the same index.
        auto f = outputs.flat( batch_index );
        f.nb_vertices.set( 1 );
        f.vertex_positions( num_vertex = 0, dim = 0 ) = 1;
        f.vertex_positions( num_vertex = 0, dim = 1 ) = 2;
        
        outputs.volume.nb_vertices( batch_index ).set( 1 );
        // see `partial_init`'s comment above: write every dim, not just the nonzero one.
        outputs.volume.vertex_positions( batch_index, num_vertex = 0, dim = 0 ) = 0;
        outputs.volume.vertex_positions( batch_index, num_vertex = 0, dim = 1 ) = 0;
        outputs.volume.vertex_positions( batch_index, num_vertex = 0, dim = 2 ) = 3;
        """ ),
        flat = loom.out( flat, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 8 } ),
        volume = loom.out( volume, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 4 } ),
    )

    # one class, two instantiations: the compile-time `nb_dims` differ, and so do the capacities.
    assert flat.nb_vertices.value == 1 and volume.nb_vertices.value == 1
    assert flat.vertex_positions.capacity == ( 8, 2 )
    assert volume.vertex_positions.capacity == ( 4, 3 )
    assert flat.vertex_positions.raw.tolist()[ 0 ] == [ 1, 2 ]
    assert volume.vertex_positions.raw.tolist()[ 0 ] == [ 0, 0, 3 ]


if test( "nested" ):
    # an aggregate field whose type is itself an aggregate: `Cell` is generated as its own C++
    # template, and `Pair` holds two instantiations of it (and forwards their parameters).
    class Cell4( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    class Pair( Aggregate ):
        left  : Cell4
        right : Cell4



    # a mapping under a field's name scopes a prescription to that field alone.
    pair = Pair( left = { "nb_dims": 2 }, right = { "nb_dims": 3 } )

    loom.ffi_call(
        "test_call_nested",
        FfiCode.per_item( code = """
        // indexing an aggregate indexes its members -- a nested one included, recursively.
        auto p = outputs.pair( batch_index );
        
        // every coordinate of the one written row is set explicitly: a fresh output buffer
        // is NOT guaranteed zero-initialized on every device (XLA's GPU allocator does not
        // zero fresh device memory, unlike a first-touch CPU page).
        p.left.nb_vertices.set( 1 );
        p.left.vertex_positions( num_vertex = 0, dim = 0 ) = 0;
        p.left.vertex_positions( num_vertex = 0, dim = 1 ) = 1;
        
        p.right.nb_vertices.set( 1 );
        p.right.vertex_positions( num_vertex = 0, dim = 0 ) = 0;
        p.right.vertex_positions( num_vertex = 0, dim = 1 ) = 0;
        p.right.vertex_positions( num_vertex = 0, dim = 2 ) = 2;
        """ ),
        # naming the aggregate covers everything below it
        pair = loom.out( pair, capacities = { "left.nb_vertices": 8, "right.nb_vertices": 4 } ),
    )

    assert pair.left.nb_vertices.value == 1 and pair.right.nb_vertices.value == 1
    assert pair.left .vertex_positions.raw.tolist()[ 0 ] == [ 0, 1 ]
    assert pair.right.vertex_positions.raw.tolist()[ 0 ] == [ 0, 0, 2 ]

if test( "vmap" ):
    need( "vmap" )
    # a `vmap` maps the call over a new axis, and the KERNEL is what runs it: the batched call is
    # one launch of one (re)compiled kernel over N items, not N calls. The body does not change --
    # `batch_index` was already there, empty. Nothing here is Jax-specific: `loom.vmap` is what
    # the driver in use provides (Jax today, Torch later), and the test only ever sees driver
    # arrays.
    class Cell5( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar



    kernel = FfiCode.per_item( code = """
    auto c = outputs.cell( batch_index );
    c.nb_vertices.set( 1 );
    c.vertex_positions( num_vertex = 0, dim = 0 ) = inputs.scale( batch_index, dim = 0 );
    c.vertex_positions( num_vertex = 0, dim = 1 ) = inputs.scale( batch_index, dim = 1 );
    """ )
    def positions_of( raw_scale ):
        cell = Cell5( nb_dims = 2 )

        # a bare tensor input, borrowing `cell`'s `dim` axis: one scale per dimension.
        scale = RealTensor[ cell.dim ]()
        scale.set( raw_scale )

        loom.ffi_call(
            "test_call_vmap",
            kernel,
            cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 4 } ),
            scale = scale,
        )
        return cell.vertex_positions.raw

    # unmapped: one cell, the batch multi-index is empty and indexing by it is a no-op.
    one = positions_of( loom.array( [ 1, 2 ] ) )
    assert one.tolist()[ 0 ] == [ 1, 2 ]

    # mapped: three cells at once. Each item reads ITS row of `scale` -- the input gained a batch
    # axis and the kernel selects it by name -- and writes ITS slice of the output.
    many = loom.vmap( positions_of )( loom.array( [ [ 1, 2 ], [ 3, 4 ], [ 5, 6 ] ] ) )
    assert many.shape == ( 3, 4, 2 )   # 3 batch items x the capacity this call asked for x dim
    assert [ item.tolist()[ 0 ] for item in many ] == [ [ 1, 2 ], [ 3, 4 ], [ 5, 6 ] ]


if test( "capacity_overflow" ):
    # a capacity is a GUESS -- only the kernel knows how many items it produces. So the kernel is
    # allowed to ask for more than it was given: `ShapeVarView::operator=` sees the count exceed
    # the capacity it was handed, records it in the call's error buffer (which is not a ShapeVar
    # business: anything that fails records there, see `support/containers/ErrorBuffer.h`), and
    # CLAMPS the count -- so whatever the body writes next stays inside the buffers this call
    # allocated. Python then reserves more and runs again, until it fits. Nothing of a failed run
    # survives: an output is a fresh buffer every time.
    class Cell6( Aggregate ):
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar   # written by the kernel: what it produced
        nb_wanted        : ShapeVar   # read by it: how many it is going to produce
        nb_dims          : CtShapeVar



    kernel = FfiCode.per_item( code = """
    auto c = outputs.cell( batch_index );
    
    // the count may not fit -- and then what one READS BACK is the capacity, never more,
    // which is what makes the loop below safe whatever happens.
    c.nb_vertices.set( c.nb_wanted );
    for ( SI n = 0; n < SI( c.nb_vertices ); ++n )
        c.vertex_positions( num_vertex = n, dim = 0 ) = n;
    """ )
    def cell_of( nb_wanted, capacity ):
        cell = Cell6( nb_dims = 2, nb_wanted = nb_wanted )
        loom.ffi_call(
            "test_call_overflow",
            kernel,
            cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": capacity } ),
        )
        return cell

    # it fits: one run, and the capacity stays the one that was asked for.
    cell = cell_of( 2, 8 )
    assert cell.nb_vertices.value == 2
    assert cell.vertex_positions.capacity == ( 8, 2 )

    # 3 vertices into a buffer of 2 -> a second run, with `max( 3, 2 * 2 ) = 4`: a capacity that
    # was exceeded once tends to be exceeded again, so we make ROOM rather than fit the count.
    cell = cell_of( 3, 2 )
    assert cell.nb_vertices.value == 3
    assert cell.vertex_positions.capacity == ( 4, 2 )
    # the 3 that the kernel WROTE, and nothing more: the 4th slot is allocated but never written,
    # and an output buffer is FRESH, not zeroed (only a SHARED output of a batched call
    # is seeded, cf. `CallArg_Tensor.cpp_seed_member`). Asserting it was 0 worked as long as
    # the allocator handed back already-zero pages -- i.e. depending on what had run before:
    # here we read 1e-323, elsewhere 6.5e-310.
    assert [ row[ 0 ] for row in cell.vertex_positions.raw.tolist() ][ :3 ] == [ 0, 1, 2 ]

    # 5 into a buffer of 1 -> `max( 5, 2 * 1 ) = 5`: this time it is the count that decides.
    cell = cell_of( 5, 1 )
    assert cell.nb_vertices.value == 5
    assert cell.vertex_positions.capacity == ( 5, 2 )
    assert [ row[ 0 ] for row in cell.vertex_positions.raw.tolist() ] == [ 0, 1, 2, 3, 4 ]

if test( "a_failure_record_raises_with_the_message_of_the_call" ):
    need( "cpu" )       # the body is host code: it records into the error buffer where it runs
    # what running again would not fix ( a cell past a hard limit, a degenerate input ) is an `ErrorKind::failure`
    # record: `id` a code of the call's own, `value` a detail. The host raises `KernelFailure` with the message the call
    # gave for that code ( `failures = { code: message }` ) -- eagerly, and from inside a trace too. A record of an
    # unknown kind is reported rather than ignored.
    from loom.drivers.CallArg_Errors import KernelFailure

    def run( x, wanted ):
        res = RealTensor[ Axis( ShapeVar( 4 ), name = "num_fail" ) ]()
        loom.ffi_call(
            "test_call_failure",
            FfiCode.inline( "if ( SI( args.inputs.wanted ) ) args.errors.record( SI( args.inputs.wanted ), 7, 42 );\n"
                            "    args.outputs.res.fill_with( queue, 1.0 );" ),
            x = x, wanted = IntTensor( wanted ), res = loom.out( res ),
            failures = { 7: "the seed {value} is past the limit" } )
        return res.raw

    assert float( run( 1.0, 0 ).sum() ) == 4
    for kind, text in ( ( 2, "test_call_failure: the seed 42 is past the limit" ), ( 5, "test_call_failure: error kind 5, code 7, value 42" ) ):
        try:
            run( 1.0, kind )
            raise AssertionError( "a failure went through" )
        except KernelFailure as e:
            assert str( e ) == text, str( e )
    if loom.resolved_framework() == "jax":
        import jax
        try:
            jax.block_until_ready( jax.jit( lambda x: run( x, 2 ) )( 1.0 ) )
            raise AssertionError( "a traced failure went through" )
        except AssertionError:
            raise
        except Exception as e:
            assert "the seed 42 is past the limit" in str( e ), str( e )


if test( "a_body_that_throws_fails_the_call" ):
    need( "cpu" )       # the body is host code: it throws where it runs
    # a C++ exception out of a body ( a library's `throw`, a device runtime that reports through one ) must never leave
    # the handler: past the C boundary it is undefined behaviour ( a crash in the framework's frames ). The generated
    # handler catches it and fails the call with its text; "out of memory" in that text makes it a RESOURCE_EXHAUSTED,
    # as a refused scratch is, with what to do about it.
    def run( x, which ):
        res = RealTensor[ Axis( ShapeVar( 4 ), name = "num_throw" ) ]()
        loom.ffi_call(
            "test_call_throw",
            FfiCode.inline( "if ( SI( args.inputs.which ) == 1 ) throw std::runtime_error( \"bad input 42\" );\n"
                            "    if ( SI( args.inputs.which ) == 2 ) throw std::runtime_error( \"device: out of memory\" );\n"
                            "    if ( SI( args.inputs.which ) == 3 ) throw 7;\n"
                            "    args.outputs.res.fill_with( queue, 1.0 );", includes = [ "stdexcept" ] ),
            x = x, which = IntTensor( which ), res = loom.out( res ) )
        return res.raw

    assert float( run( 1.0, 0 ).sum() ) == 4
    for which, texts in ( ( 1, [ "the kernel's body raised: bad input 42" ] ),
                          ( 2, [ "RESOURCE_EXHAUSTED", "out of memory on the device", "device: out of memory" ] ),
                          ( 3, [ "not a std::exception" ] ) ):
        try:
            run( 1.0, which )
            raise AssertionError( "an exception went through" )
        except AssertionError:
            raise
        except Exception as e:
            for t in texts:
                assert t in str( e ), ( t, str( e ) )


if test( "der" ):
    need( "grad" )
    # a differentiable call: `code` computes the output, `backward` the input gradients. The
    # backward is generated as an ORDINARY kernel call -- its inputs are the forward inputs and
    # outputs plus the output cotangents (`grad_for_out`), its output the input cotangent
    # (`grad_for_inp`). Jax reaches it through a `custom_vjp` rule.
    #
    # An INTEGER tensor is non-differentiable and non-perturbable: it never gets a `grad_for_`.
    # A symbolically-zero output cotangent lowers to a `ZeroTensor` (`grad_for_out.surely_null`
    # is a compile-time true), and a non-perturbed input gradient to a `NoneTensor`
    # (`grad_for_inp.is_valid` a compile-time false) -- either lets the body drop a term at
    # compile time rather than move or multiply a buffer of zeros.
    forward = FfiCode.per_item( code = """
            outputs.out = 2 * inputs.inp + 100;
        """ )
    backward = FfiCode.per_item( """
            if ( ! grad_of_outputs.out.surely_null && grad_of_inputs.inp.is_valid )
                grad_of_inputs.inp = 2 * grad_of_outputs.out;
        """, computed_grads = "computed_grads.inp_from_out = true;" )
    def fwd_of( x ):
        inp = RealTensor()
        inp.set( x )
        out = RealTensor()
        loom.ffi_call(
            "test_call_der",
            forward,
            backward,
            out = loom.out( out ),
            inp = inp,
        )
        return out.raw

    # forward: 2 * 17 + 100 = 134
    assert float( fwd_of( loom.array( 17.0 ) ) ) == 134

    # backward: d( 2 * inp + 100 ) / d inp = 2
    g = loom.grad( fwd_of )( loom.array( 17.0 ) )
    assert float( g ) == 2


if test( "der_reads_the_attributes_of_the_call" ):
    need( "grad" )
    # a bare `int` crosses as an FFI attribute ( `CallArg_Attr` ): the backward reads it as the forward does, under the same name
    forward = FfiCode.per_item( code = "outputs.out = SI( inputs.scale ) * inputs.inp;" )
    backward = FfiCode.per_item( """
            if ( ! grad_of_outputs.out.surely_null && grad_of_inputs.inp.is_valid )
                grad_of_inputs.inp = SI( inputs.scale ) * grad_of_outputs.out;
        """, computed_grads = "computed_grads.inp_from_out = true;" )
    def scaled( x, scale ):
        inp = RealTensor()
        inp.set( x )
        out = RealTensor()
        loom.ffi_call( "test_call_der_attr", forward, backward, out = loom.out( out ), inp = inp, scale = scale )
        return out.raw

    assert float( scaled( loom.array( 2.0 ), 3 ) ) == 6
    assert float( loom.grad( lambda x: scaled( x, 3 ) )( loom.array( 2.0 ) ) ) == 3
    assert float( loom.grad( lambda x: scaled( x, 5 ) )( loom.array( 2.0 ) ) ) == 5


if test( "der_symbolic_zero" ):
    need( "grad" )
    # two outputs, and a loss that uses only one of them: the cotangent of the UNUSED output is a
    # symbolic zero, so `grad_for_out_b` reaches the backward kernel as a `ZeroTensor` -- read as
    # 0, no buffer. The body multiplies by it and the term simply vanishes.
    forward = FfiCode.per_item( code = """
            outputs.out_a = 2 * inputs.inp;
            outputs.out_b = 3 * inputs.inp;
        """ )
    backward = FfiCode.per_item( """
            grad_of_inputs.inp = 2 * grad_of_outputs.out_a + 3 * grad_of_outputs.out_b;
        """, computed_grads = "computed_grads.inp_from_out_a = computed_grads.inp_from_out_b = true;" )
    def only_a( x ):
        inp = RealTensor()
        inp.set( x )
        out_a = RealTensor()
        out_b = RealTensor()
        loom.ffi_call(
            "test_call_der_sz",
            forward,
            backward,
            out_a = loom.out( out_a ),
            out_b = loom.out( out_b ),
            inp = inp,
        )
        return out_a.raw   # `out_b` is never used: its cotangent is a symbolic zero

    # d( 2 * inp ) / d inp = 2 -- the `3 * grad_for_out_b` term drops (ZeroTensor)
    g = loom.grad( only_a )( loom.array( 5.0 ) )
    assert float( g ) == 2


if test( "der_non_perturbed" ):
    need( "grad" )
    # two float inputs, but only one is a function of the differentiated variable: the other is a
    # constant, so Jax does not perturb it. Its gradient is never requested, so `grad_for_bias`
    # reaches the backward kernel as a `NoneTensor` -- `is_valid` is a compile-time false, and
    # the body simply does not compute it (nor is a buffer allocated for it).
    forward = FfiCode.per_item( code = """
            outputs.out = inputs.inp + inputs.bias;
        """ )
    backward = FfiCode.per_item( """
            // the perturbation is a COMPILE-TIME fact here: `grad_of_inputs.inp` is a real
            // gradient buffer, `grad_of_inputs.bias` a `NoneTensor` (inputs.bias is never perturbed).
            static_assert( grad_of_inputs.inp .is_valid );
            static_assert( ! grad_of_inputs.bias.is_valid );
            
            // a `NoneTensor` has no `operator=`, so its write must be dropped at COMPILE
            // time -- `if constexpr` on `is_valid`, not a runtime `if`.
            if constexpr ( grad_of_inputs.inp.is_valid )
                grad_of_inputs.inp = grad_of_outputs.out;
            if constexpr ( grad_of_inputs.bias.is_valid )
                grad_of_inputs.bias = grad_of_outputs.out;
        """, computed_grads = "computed_grads.inp_from_out = computed_grads.bias_from_out = true;" )
    def loss( x ):
        inp = RealTensor()
        inp.set( x )
        bias = RealTensor()
        bias.set( loom.array( 100.0 ) )   # a constant: not a function of `x`, so non-perturbed
        out = RealTensor()
        loom.ffi_call(
            "test_call_der_np",
            forward,
            backward,
            out = loom.out( out ),
            inp = inp,
            bias = bias,
        )
        return out.raw

    assert float( loss( loom.array( 5.0 ) ) ) == 105

    # d( inp + bias ) / d inp = 1 -- `bias` is never perturbed, so `grad_for_bias` is a NoneTensor
    g = loom.grad( loss )( loom.array( 5.0 ) )
    assert float( g ) == 1


if test( "der_computed_grads" ):
    need( "grad" )
    # the adjoint SAYS which derivatives it computes: one flag per pair ( output, input ),
    # `computed_grads.<input>_from_<output>`, false until the C++ sets it. Every pair a
    # differentiation asks for ( a cotangent that is not a symbolic zero, times an input that is
    # perturbed ) must be set, otherwise the call fails -- instead of a gradient without its term.
    #
    # Here the adjoint only knows d out_a / d inp. A loss on `out_a` passes ( `out_b`'s cotangent is a
    # symbolic zero, the pair is not asked ); a loss on `out_b` is refused.
    forward = FfiCode.per_item( code = """
            outputs.out_a = 2 * inputs.inp;
            outputs.out_b = 3 * inputs.inp;
        """ )
    per_item = FfiCode.per_item( """
            if constexpr ( grad_of_inputs.inp.is_valid )
                grad_of_inputs.inp = 2 * grad_of_outputs.out_a;
        """, computed_grads = "computed_grads.inp_from_out_a = true;" )
    # a handler sets them in `args`, where it chooses what it computes -- in an `if`, here
    handler = FfiCode( code = """
        namespace {
            struct Bwd {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    args.grad_of_inputs.inp( coords ) = 2 * args.grad_of_outputs.out_a( coords );
                }
            };

            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                if constexpr ( DECAYED_TYPE_OF( args.grad_of_inputs.inp )::is_valid ) {
                    queue.run_parallel( Bwd(), args.grad_of_inputs.inp.domain(), args, batch_axes );
                    args.computed_grads.from_out_a.inp = true;   // the nested view, same flag
                }
            }
        }
    """ )
    def run( bwd, which ):
        def loss( x ):
            inp = RealTensor()
            inp.set( x )
            out_a, out_b = loom.ffi_call( "test_call_der_cg", forward, bwd,
                                          out_a = loom.out( RealTensor() ),
                                          out_b = loom.out( RealTensor() ), inp = inp )
            return ( out_a if which == "a" else out_b ).raw
        return float( loom.grad( loss )( loom.array( 5.0 ) ) )

    for bwd in ( per_item, handler ):
        assert run( bwd, "a" ) == 2
        try:
            run( bwd, "b" )
        except Exception as e:
            assert "d out_b / d inp" in str( e ) and "computed_grads.from_out_b.inp" in str( e ), str( e )
        else:
            raise AssertionError( "expected a refusal" )


if test( "der_shape_var" ):
    need( "grad" )
    # a differentiable tensor whose shape is driven by a `ShapeVar`: the gradient of an input is
    # allocated at the input's capacity, read back from its buffer through the axis they share.
    n = ShapeVar()
    ax = Axis( n )
    ax.name = "n"   # a standalone axis: stamp the name the generated C++ uses (`DEFINE_AXIS( n )`)

    forward = FfiCode.per_item( code = """
            outputs.out( n = 0 ) = 2 * inputs.vec( n = 0 );
            outputs.out( n = 1 ) = 3 * inputs.vec( n = 1 );
        """ )
    backward = FfiCode.per_item( """
            if ( grad_of_inputs.vec.is_valid && ! grad_of_outputs.out.surely_null ) {
                grad_of_inputs.vec( n = 0 ) = 2 * grad_of_outputs.out( n = 0 );
                grad_of_inputs.vec( n = 1 ) = 3 * grad_of_outputs.out( n = 1 );
            }
        """, computed_grads = "computed_grads.vec_from_out = true;" )
    def loss( x ):
        vec = RealTensor[ ax ]()
        vec.set( x )            # length-2 vector -> `n` is solved to 2 from the data
        out = RealTensor[ ax ]()
        loom.ffi_call(
            "test_call_der_sv",
            forward,
            backward,
            out = loom.out( out ),
            vec = vec,
        )
        return out.raw.sum()    # loss = 2*vec[0] + 3*vec[1]

    assert float( loss( loom.array( [ 1.0, 1.0 ] ) ) ) == 5

    # d loss / d vec = [ 2, 3 ], and the gradient buffer is sized like `vec` (capacity 2)
    g = loom.grad( loss )( loom.array( [ 1.0, 1.0 ] ) )
    assert [ float( v ) for v in g ] == [ 2, 3 ]


if test( "der_aggregate" ):
    need( "grad" )
    # differentiating through an AGGREGATE argument: the backward gets a `grad_for_cell` of the
    # same class, mirrored member by member -- `grad_for_cell.data` is the gradient of the input
    # `cell.data`, allocated at its capacity (the shared `nn` resolves it). The residual `cell`
    # re-enters under its forward name; non-tensor members (`n`, `nn`) are shared.
    class Vec( Aggregate ):
        data : RealTensor[ "n" ]
        n    : Axis[ "nn" ]
        nn   : CtShapeVar


    forward = FfiCode.per_item( code = """
            outputs.out = 2 * inputs.cell.data( n = 0 ) + 3 * inputs.cell.data( n = 1 );
        """ )
    backward = FfiCode.per_item( """
            if ( ! grad_of_outputs.out.surely_null && grad_of_inputs.cell.data.is_valid ) {
                grad_of_inputs.cell.data( n = 0 ) = 2 * grad_of_outputs.out;
                grad_of_inputs.cell.data( n = 1 ) = 3 * grad_of_outputs.out;
            }
        """, computed_grads = "computed_grads.cell_data_from_out = true;" )
    def loss( x ):
        cell = Vec( nn = 2 )
        cell.data = x           # a float INPUT member
        out = RealTensor()          # a bare scalar output
        loom.ffi_call(
            "test_call_der_agg",
            forward,
            backward,
            out = loom.out( out ),
            cell = cell,
        )
        return out.raw          # loss = 2*data[0] + 3*data[1]

    assert float( loss( loom.array( [ 1.0, 1.0 ] ) ) ) == 5

    # d loss / d cell.data = [ 2, 3 ], returned through `grad_for_cell.data`
    g = loom.grad( loss )( loom.array( [ 1.0, 1.0 ] ) )
    assert [ float( v ) for v in g ] == [ 2, 3 ]


if test( "batch_alignment_forced" ):
    # PHYSICAL LAYOUT, end to end. Our OWN batch machinery (`batch_axes`, not a jax vmap) runs the
    # kernel over a leading axis. With a hardware BYTE alignment, the flattened batch dimension is
    # PADDED so its byte size aligns -- the output buffer is physically larger than the logical
    # batch count. The kernel still iterates only the real items (`global_batch_indices` is the
    # prescribed batch size, not the capacity), and the result reads back LOGICALLY identical.
    #
    # This exercises the non-identity path completely: a padded `jax_out_spec`, the 4-arg
    # `tensor_view` (logical extents + physical BYTE strides), and `Tensor.value`'s gather.
    from loom.tensor import new_batch_axis

    class Cell7( Aggregate ):
        scale            : RealTensor[ "dim" ]
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar


    kernel = FfiCode.per_item( code = """
    auto c = outputs.cell( batch_index );
    c.nb_vertices.set( 1 );
    c.vertex_positions( num_vertex = 0, dim = 0 ) = c.scale( dim = 0 );
    c.vertex_positions( num_vertex = 0, dim = 1 ) = c.scale( dim = 1 );
    """ )
    def run( alignment ):
        cell = Cell7( nb_dims = 2, batch_axes = [ new_batch_axis( 3 ) ] )
        cell.scale = loom.array( [ [ 1, 2 ], [ 3, 4 ], [ 5, 6 ] ] )
        loom.ffi_call(
            "test_call_batch_align",
            kernel,
            cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": 4 } ),
            batch_alignment = alignment,
        )
        return cell.vertex_positions

    plain  = run( 1 )
    padded = run( 32 )    # 32 bytes / 8 (fp64) = 4 items -> batch of 3 rounds up to 4

    # padding really happened: the physical buffer gained rows (leading dim 4, not 3) ...
    assert padded.raw.shape[ 0 ] == 4
    assert plain.raw.shape[ 0 ] == 3

    # ... yet the LOGICAL value read back is byte-for-byte the one the unpadded run produced:
    # each batch item wrote its own `scale` row into vertex 0.
    want = [ [ [ 1, 2 ] ], [ [ 3, 4 ] ], [ [ 5, 6 ] ] ]
    assert plain.value.tolist()  == want
    assert padded.value.tolist() == want


if test( "an_aligned_layout_does_not_put_the_sizes_in_the_source" ):
    # The extents and byte strides of a buffer with a NON-identity layout (a device that aligns its batches) used to be
    # LITERALS of the generated source: every size was another kernel, and a catalogue could only serve the sizes it was built
    # with. They cross as FFI attributes now. Two batches of different sizes, same alignment: ONE kernel.
    from loom.compilation import journal
    from loom.tensor import new_batch_axis

    class Cell8( Aggregate ):
        scale            : RealTensor[ "dim" ]
        vertex_positions : RealTensor[ "num_vertex", "dim" ]

        num_vertex       : Axis[ "nb_vertices" ]
        dim              : Axis[ "nb_dims" ]

        nb_vertices      : ShapeVar
        nb_dims          : CtShapeVar

    kernel = FfiCode.per_item( code = """
    auto c = outputs.cell( batch_index );
    c.nb_vertices.set( 1 );
    c.vertex_positions( num_vertex = 0, dim = 0 ) = c.scale( dim = 0 );
    c.vertex_positions( num_vertex = 0, dim = 1 ) = c.scale( dim = 1 );
    """ )
    def run( nb_items, capacity ):
        cell = Cell8( nb_dims = 2, batch_axes = [ new_batch_axis( nb_items ) ] )
        cell.scale = loom.array( [ [ float( i ), float( 10 * i ) ] for i in range( nb_items ) ] )
        loom.ffi_call(
            "test_call_aligned_sizes",
            kernel,
            cell = loom.out( cell, writes = ( "nb_vertices", "vertex_positions" ), capacities = { "nb_vertices": capacity } ),
            batch_alignment = 32,
        )
        return cell.vertex_positions

    first = run( 3, 4 )
    before = journal.stats()
    second = run( 7, 6 )
    after = journal.stats()
    assert after[ "kernels" ] == before[ "kernels" ], f"another size built another kernel ({ before[ 'kernels' ] } -> { after[ 'kernels' ] })"
    assert first.value.tolist()  == [ [ [ float( i ), float( 10 * i ) ] ] for i in range( 3 ) ]
    assert second.value.tolist() == [ [ [ float( i ), float( 10 * i ) ] ] for i in range( 7 ) ]


if test( "physical_axis_reorder" ):
    # PHASE 3: a physical-order REORDER. The input tensor is stored COLUMN-MAJOR (its two axes
    # permuted in memory), a layout with NON-MONOTONIC strides. The kernel indexes it by LOGICAL
    # name (`row=`, `col=`) and must recover the right values -- proving the 4-arg `tensor_view`
    # honours an arbitrary per-axis stride, so a hardware reorder is pure performance.
    import numpy
    from loom.tensor import PhysicalLayout
    from loom.tensor import ReferenceShape
    from loom.tensor import Storage
    from loom import Axis, ShapeVar, Tensor

    kernel = FfiCode.per_item( code = """
    outputs.out( batch_index, row = 0, col = 0 ) = inputs.m( batch_index, row = 0, col = 0 );
    outputs.out( batch_index, row = 0, col = 1 ) = inputs.m( batch_index, row = 0, col = 1 );
    outputs.out( batch_index, row = 1, col = 0 ) = inputs.m( batch_index, row = 1, col = 0 );
    outputs.out( batch_index, row = 1, col = 1 ) = inputs.m( batch_index, row = 1, col = 1 );
    """ )
    row = Axis( ShapeVar( 2 ), name = "row" )
    col = Axis( ShapeVar( 2 ), name = "col" )

    # logical m = [ [ 1, 2 ], [ 3, 4 ] ], but laid out column-major: phys strides [ row=1, col=2 ].
    L = PhysicalLayout.of( [ 2, 2 ], [ False, False ], phys_num = [ 1, 0 ] )
    assert L.buffer_shape == [ 2, 2 ] and L.strides == [ 1, 2 ] and not L.is_identity

    m = RealTensor[ row, col ]()
    m.storage = Storage.of( loom.array( [ [ 1, 3 ], [ 2, 4 ] ] ),   # the physical (col-major) buffer
                            ReferenceShape.from_dense_shape( [ 2, 2 ] ), L )
    assert host( m.value ).tolist() == [ [ 1, 2 ], [ 3, 4 ] ]   # reads back logical

    out = RealTensor[ row, col ]()
    loom.ffi_call(
        "test_call_phys_reorder",
        kernel,
        m = m,
        out = loom.out( out ),
    )

    # the kernel read the permuted input by name and copied it: the logical value is preserved.
    assert host( out.value ).tolist() == [ [ 1, 2 ], [ 3, 4 ] ]


if test( "fill_crosses_as_a_storageless_FillTensor" ):
    # A FILL is a value whose every element reads the same scalar. It crosses the FFI as ONE rank-0
    # buffer -- not as an [n] array -- and its logical extents are not baked into the source either:
    # the C++ view reads them off a SIBLING argument that carries the same axis. So one compiled
    # kernel serves any fill value and any size.
    from loom.tensor import Fill
    import numpy

    n   = ShapeVar()
    num = Axis( n, name = "num" )

    x = RealTensor[ num ]( [ 10.0, 20.0, 30.0, 40.0 ] )
    f = RealTensor[ num ].filled_with( 2.5 )
    assert isinstance( f.storage, Fill ) and f.is_fill
    assert f.raw.shape == ()            # ONE scalar backs it...
    assert f.capacity == ( 4, )         # ...over four logical elements

    out = RealTensor[ num ]()

    loom.ffi_call(
        "test_call_fill",
        FfiCode.per_item( code = """
        // the same scalar whatever the index -- indexing a fill ignores the index
        outputs.out( batch_index, num = 0 ) = inputs.x( batch_index, num = 0 ) * inputs.f( batch_index, num = 0 );
        outputs.out( batch_index, num = 1 ) = inputs.x( batch_index, num = 1 ) * inputs.f( batch_index, num = 3 );
        // its logical extent, filled in from the sibling buffer that carries `num`
        outputs.out( batch_index, num = 2 ) = inputs.f.size();
        // and it is a distinct TYPE, not a TensorView the kernel has to test
        static_assert( ! std::is_same_v< decltype( inputs.f ), decltype( inputs.x ) > );
        outputs.out( batch_index, num = 3 ) = 0;
        """ ),
        x = x,
        f = f,
        out = loom.out( out ),
    )

    assert host( out.value ).tolist() == [ 25.0, 50.0, 4.0, 0.0 ]


if test( "a_plain_count_crosses_by_value_not_through_a_buffer" ):
    # A count is ONE integer. When the host knows it and the kernel only READS it, sending it
    # through a device buffer costs an allocation, a transfer and a dereference per read, and buys
    # nothing -- the value is uniform over the whole call. So it travels as an FFI attribute and
    # lands in the kernel as a `ScalarValue<SI>`, in registers.
    #
    # A buffer is kept exactly where it is unavoidable: a count the KERNEL writes (that is where
    # the result goes), a RAGGED one (a count per segment), or one the host does not know.
    import numpy

    class Counter( Aggregate ):
        out       : RealTensor[ "num" ]

        num       : Axis[ "nb_out" ]

        nb_out    : ShapeVar     # written by the kernel -> a buffer: it is the result
        nb_wanted : ShapeVar     # prescribed, only read   -> crosses by value

    kernel = FfiCode.per_item( code = """
    auto c = outputs.cnt( batch_index );
    
    static_assert( std::is_same_v< std::decay_t< decltype( c.nb_wanted.view ) >, ScalarValue<SI> >,
                   "a host-known, read-only count must cross by value" );
    static_assert( ! std::is_same_v< std::decay_t< decltype( c.nb_out.view ) >, ScalarValue<SI> >,
                   "a count the kernel writes needs a real buffer" );
    
    c.nb_out.set( c.nb_wanted );
    for ( SI n = 0; n < SI( c.nb_out ); ++n )
        c.out( num = n ) = 10 * n;
    """ )
    cnt = Counter( nb_wanted = 3 )
    loom.ffi_call(
        "test_call_scalar_count",
        kernel,
        cnt = loom.out( cnt, writes = ( "nb_out", "out" ), capacities = { "nb_out": 8 } ),
    )

    assert cnt.nb_out.value == 3
    assert host( cnt.out.value ).tolist() == [ 0.0, 10.0, 20.0 ]


if test( "a_bare_output_is_seeded" ):
    # AN OUTPUT BUFFER GETS SEEDED, even when the tensor is passed BARE.
    #
    # `JaxFfi._render_call` asks each root argument that has one for a `cpp_seed_root`, and
    # only AGGREGATES had one: a bare tensor output -- the simplest case -- was
    # never seeded, even though `LOOM_ZERO_OUTPUTS` promises the opposite.
    #
    # We test it under `poison` and not under the default zero: a freshly allocated buffer is
    # often zero by luck, so the default does not tell "seeded" from "lucky". The poison,
    # on the other hand, can only come from the seeding -- and that is also what makes it useful: a forgotten
    # write becomes a NaN that propagates, instead of a credible zero that passes the tests.
    import math, os
    import numpy

    previous = os.environ.get( "LOOM_ZERO_OUTPUTS" )
    os.environ[ "LOOM_ZERO_OUTPUTS" ] = "poison"
    try:
        n = ShapeVar( 8 )
        ax = Axis( n )
        ax.name = "seed_n"

        out = RealTensor[ ax ]()
        loom.ffi_call(
            "test_seed_bare",
            FfiCode.per_item( code = "outputs.out( seed_n = 0 ) = 1;" ),
            out = loom.out( out ),
        )

        vals = host( out.raw ).reshape( -1 ).tolist()
        assert vals[ 0 ] == 1
        assert all( math.isnan( v ) for v in vals[ 1 : ] ), vals
    finally:
        if previous is None:
            del os.environ[ "LOOM_ZERO_OUTPUTS" ]
        else:
            os.environ[ "LOOM_ZERO_OUTPUTS" ] = previous


if test( "a_live_batch_axis_does_not_rename_the_kernel" ):
    # THE NAME OF A BATCH AXIS MUST NOT REACH THE SOURCE.
    #
    # `CallArgsAnalysis` renames the batch axes of a call to `batch_0`, `batch_1`, ... in
    # the order in which they appear there. Without that, the name came from the `Axis` object, hence from a pool
    # of indices borrowed for the LIFETIME of objects: two structurally identical calls yielded
    # two different sources as soon as their axes were alive AT THE SAME TIME -- which is what
    # every call chain that the adjoint has to walk back does. Measured before the fix on a chain of
    # ten steps: 30 kernels compiled instead of 3.
    #
    # Hence the shape of the test: we HOLD the first axis during the second call. That is
    # exactly the situation that used to produce a fresh name.
    from loom.compilation import journal
    from loom.tensor import new_batch_axis

    class Output( Aggregate ):
        val : RealTensor


    kernel = FfiCode.per_item( code = "outputs.res.val( batch_index ) = 1;" )
    def make_call():
        axis = new_batch_axis( 3, prefix = "trial" )
        res = Output( batch_axes = [ axis ] )
        loom.ffi_call(
            "test_canonical_axis",
            kernel,
            res = loom.out( res ),
        )
        return axis, res

    alive = [ make_call() ]                       # the axis stays alive: that is the point
    before = journal.stats()
    alive.append( make_call() )
    after = journal.stats()

    assert after[ "kernels" ] == before[ "kernels" ], \
        f"the second call built one more kernel ({ before[ 'kernels' ] } -> { after[ 'kernels' ] })"
    assert after[ "reuses" ] > before[ "reuses" ], "the second call did not reuse the first one's target"
    # `.value` AND NOT `.raw`: `raw` is the buffer, sized to the CAPACITY. The batch
    # alignment is 128 bytes on CUDA, so a batch of 3 occupies SIXTEEN slots in fp64 -- and this
    # assertion used to compare the 16 to a list of 3. It was the last failure in the tree, and
    # it was that very trap.
    assert [ float( v ) for v in alive[ 1 ][ 1 ].val.value ] == [ 1.0, 1.0, 1.0 ]


if test( "a_bare_tensor_carries_its_batch_axis" ):
    # A BATCH BY HAND, without an aggregate: a tensor declared over a `new_batch_axis` makes the call
    # batched over it -- the kernel gets it in `batch_axes`, as it would from a `vmap`
    from loom.tensor import new_batch_axis

    kernel = FfiCode( code = """
        namespace {
            struct RowSum {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    auto line = args.inputs.m( coords );
                    TF s = 0;
                    for ( SI k = 0; k < line.size( col ); ++k )
                        s += line( col = k );
                    args.outputs.s( coords ) = s;
                }
            };
            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                queue.run_parallel( RowSum(), batch_axes + args.inputs.m.domain( row ), args, batch_axes );
            }
        }
    """ )
    row = Axis( ShapeVar(), name = "row" )
    col = Axis( ShapeVar(), name = "col" )
    b = new_batch_axis( 2 )
    m = [ [ [ 0, 1, 2 ], [ 3, 4, 5 ] ], [ [ 0, 2, 4 ], [ 6, 8, 10 ] ] ]
    s = loom.ffi_call( "test_call_bare_batch", kernel,
        m = RealTensor[ b, row, col ]( m ),
        s = loom.out( RealTensor[ b, row ]() ),
    )
    assert host( s.value ).tolist() == [ [ 3, 12 ], [ 6, 24 ] ]


if test( "a_raw_value_goes_in_as_it_is" ):
    # WHAT WE NO LONGER WRITE. A numpy array, a framework array, a python float
    # go through WITHOUT wrapping: `Tensor.as_tensor` reads their kind ( a fact ) and leaves the
    # size to the driver ( a policy ) -- exactly what `RealTensor( u )` used to do by
    # hand. The axes are deduced from the shape, hence anonymous, hence named by their POSITION
    # in the C++: two values of the same rank land on the same grid.
    import numpy

    kernel = FfiCode( code = """
        namespace {
            struct AddShift {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    const TF d = args.inputs.shift;
                    args.outputs.output_value( coords ) = args.inputs.input_value( coords ) + d;
                }
            };

            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                queue.run_parallel( AddShift(), args.outputs.output_value.domain(), args, batch_axes );
            }
        }
    """ )

    input_value = numpy.arange( 6.0 ).reshape( 2, 3 )    # neither a loom tensor nor a framework array
    output_value = RealTensor.like( input_value )              # `like` reads the shape of a raw value

    loom.ffi_call(
        "test_raw_value",
        kernel,
        input_value = input_value,
        shift = 10.0,
        output_value = loom.out( output_value ),
    )

    assert host( output_value.raw ).tolist() == [ [ 10, 11, 12 ], [ 13, 14, 15 ] ]

    # ... EXCEPT as an output: the tensor would be built by the call, so the result would have nowhere
    # to go back to. It is said out loud, instead of being written into the void.
    try:
        loom.ffi_call(
            "test_raw_value",
            kernel,
            input_value = input_value,
            shift = 10.0,
            output_value = loom.out( numpy.zeros( ( 2, 3 ) ) ),
        )
        assert False, "a raw output should have been rejected"
    except ValueError as e:
        assert "raw" in str( e ), e


if test( "the_role_is_said_on_the_value" ):
    # THE ARGUMENT VOCABULARY OF `ffi_call`. The role is carried by the value, not by a
    # list of paths on the side -- so it cannot designate anything other than it, and the names
    # that `loom.ffi_call` used to reserve are handed back to the kernel.
    import numpy
    import loom

    # `output_attributes` IS HERE A KERNEL ARGUMENT, and it lives at `args.inputs.output_attributes`.
    # That is the test: this name used to be stolen by `loom.ffi_call`, and writing it there would have declared an empty list of
    # outputs. Under groups the first level only contains the groups, so nothing
    # can be stolen anymore.
    add_shift = FfiCode( code = """
        namespace {
            struct AddShift {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    const TF d = args.inputs.output_attributes;
                    args.outputs.output_value( coords ) = args.inputs.input_value( coords ) + d;
                }
            };

            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                queue.run_parallel( AddShift(), args.outputs.output_value.domain(), args, batch_axes );
            }
        }
    """ )

    input_value = numpy.arange( 6.0 ).reshape( 2, 3 )
    expected = [ [ 10, 11, 12 ], [ 13, 14, 15 ] ]

    output_value = RealTensor.like( input_value )
    returned = loom.ffi_call( "test_role_out", add_shift,
                           input_value = input_value,
                           output_attributes = 10.0,
                           output_value = loom.out( output_value ) )

    # `loom.out` RETURNS THE OBJECT THAT WAS GIVEN -- it was already ours, the result was
    # written back into it. That is what allows `return loom.ffi_call( ... )` instead of build, call, return.
    assert returned is output_value
    assert host( output_value.raw ).tolist() == expected


if test( "a_mutable_argument_returns_its_new_value" ):
    # ONE NAME, TWO BUFFERS. The inputs and the outputs of a call are disjoint, so an in-place
    # update is two buffers plus a rebinding: that is what `loom.mutable` writes.
    import numpy
    import loom

    add_shift = FfiCode( code = """
        namespace {
            struct AddShift {
                HD void operator()( auto coords, auto &&args, auto batch_axes ) const {
                    const TF d = args.inputs.shift;
                    args.outputs.v( coords ) = args.inputs.v( coords ) + d;
                }
            };

            void kernel( auto &&queue, auto &&batch_axes, auto &&args ) {
                queue.run_parallel( AddShift(), args.outputs.v.domain(), args, batch_axes );
            }
        }
    """ )

    input_value = numpy.arange( 6.0 ).reshape( 2, 3 )
    expected = [ [ 10, 11, 12 ], [ 13, 14, 15 ] ]

    # WHAT COMES BACK IS OF THE SAME KIND AS WHAT WAS GIVEN. A raw array...
    raw = loom.ffi_call( "test_role_mut", add_shift, v = loom.mutable( input_value ), shift = 10.0 )
    assert not isinstance( raw, Tensor )
    assert host( raw ).tolist() == expected

    # ... a loom tensor.
    tensor = loom.ffi_call( "test_role_mut", add_shift,
                             v = loom.mutable( RealTensor( input_value ) ), shift = 10.0 )
    assert isinstance( tensor, Tensor )
    assert host( tensor.raw ).tolist() == expected

    # a chain: that is what `mutable` buys, and the result must be that of the repeated steps
    v = input_value
    for _ in range( 3 ):
        v = loom.ffi_call( "test_role_mut", add_shift, v = loom.mutable( v ), shift = 10.0 )
    assert host( v ).tolist() == [ [ 30, 31, 32 ], [ 33, 34, 35 ] ]

    # THE DERIVED NAMES GO INTO THE SAME NAMESPACE: a collision would make the kernel read the
    # wrong buffer, silently. It is rejected.
    try:
        loom.ffi_call( "test_role_mut", add_shift, v = loom.mutable( input_value ),
                       v_input = input_value, shift = 10.0 )
        assert False, "the collision on 'v_input' should have been rejected"
    except ValueError as e:
        assert "v_input" in str( e ), e


if test( "writes_and_reads_say_the_same_thing_from_both_ends" ):
    # THE LIST IS EXCLUSIVE, and can be stated from whichever end you want: `writes` names what the kernel
    # WRITES, `reads` what it LEAVES. The rest follows, and the two forms must give the same
    # call -- we simply give the shortest.
    import numpy

    class Grid( Aggregate ):
        values  : RealTensor[ "num_cell" ]
        count   : ShapeVar      # what the kernel writes
        size   : ShapeVar      # a DECLARATION: the kernel reads it, and it sizes
        num_cell : Axis[ "size" ]

    # `g` is ONE argument, so it lives in ONE group -- that of its marker. The `writes` / `reads`
    # split does not change where it lives, it changes the io POLICY of each member:
    # `size` is read under `outputs.g`, and it is indeed an input ( nothing zeroed it ).
    kernel = FfiCode.per_item( code = """
        const SI n = SI( outputs.g.size );
        outputs.g.count.set( n );
        for ( SI i = 0; i < n; ++i )
            outputs.g.values( num_cell = i ) = 10 + i;
    """ )

    def filled( **role ):
        return loom.ffi_call( "test_writes_reads", kernel,
                              g = loom.out( Grid( size = 4 ), **role ) )

    via_writes = filled( writes = ( "values", "count" ) )
    via_reads    = filled( reads = ( "size", ) )

    for g in ( via_writes, via_reads ):
        # `loom.out` returns the object: there was no need to build it on a separate line
        assert isinstance( g, Grid )
        assert host( g.values.value ).tolist() == [ 10.0, 11.0, 12.0, 13.0 ]
        assert int( g.count ) == 4
        # and `size` was NOT zeroed: that is the whole point of the split
        assert int( g.size ) == 4

    # both ends at once could contradict each other: rejected
    try:
        filled( writes = ( "values", ), reads = ( "size", ) )
        assert False, "writes and reads together must be rejected"
    except ValueError:
        pass

    # a typo does not go through silently, in either direction
    for wrong in ( dict( writes = ( "valuez", ) ), dict( reads = ( "siz", ) ) ):
        try:
            filled( **wrong )
            assert False, f"a name that designates nothing must be rejected ( { wrong } )"
        except ValueError:
            pass
    print( "writes and reads: same call, and both lists are checked" )


if test( "an_argument_is_brought_up_to_date_before_the_call" ):
    # `ffi_before_call` on the class of a top-level argument runs before the call reads it: a member left stale by a setter
    # ( here `total`, the sum of `values` ) is redone there, and only when a call actually takes the object.
    class Summed( Aggregate ):
        values : RealTensor[ "num_value" ]
        total  : RealTensor[ "num_one" ]
        num_value : Axis[ "nb_values" ]
        num_one   : Axis[ "nb_ones" ]
        nb_values : ShapeVar
        nb_ones   : ShapeVar

        def ffi_before_call( self ):
            if self.stale:
                self.redone += 1
                self.total = loom.ffi_call(
                    "test_call_before_total",
                    FfiCode.inline( code = """
                    double s = 0;
                    for ( SI i = 0; i < SI( args.inputs.values.shape( 0 ) ); ++i ) s += args.inputs.values( i );
                    args.outputs.total( 0 ) = s;
                    """ ),
                    values = self.values,
                    total = loom.out( RealTensor[ Axis( ShapeVar( 1 ), name = "num_one" ) ]() ),
                    has_dynamic_capacity = False,
                ).raw
                self.stale = False

    s = Summed( values = RealTensor[ Axis( ShapeVar( 3 ), name = "num_value" ) ]( [ 1.0, 2.0, 3.0 ] ),
                total = RealTensor[ Axis( ShapeVar( 1 ), name = "num_one" ) ]( [ 0.0 ] ) )
    s.stale, s.redone = True, 0
    res = loom.ffi_call(
        "test_call_before_read",
        FfiCode.inline( code = "args.outputs.res( 0 ) = args.inputs.s.total( 0 );" ),
        s = s,
        res = loom.out( RealTensor[ Axis( ShapeVar( 1 ), name = "num_res" ) ]() ),
        has_dynamic_capacity = False,
    )
    assert host( res.raw ).tolist() == [ 6.0 ], host( res.raw )
    assert s.redone == 1
    loom.ffi_call(                                         # ( up to date: not redone )
        "test_call_before_read",
        FfiCode.inline( code = "args.outputs.res( 0 ) = args.inputs.s.total( 0 );" ),
        s = s,
        res = loom.out( RealTensor[ Axis( ShapeVar( 1 ), name = "num_res" ) ]() ),
        has_dynamic_capacity = False,
    )
    assert s.redone == 1
