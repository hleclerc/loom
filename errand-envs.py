"""Where loom runs, one environment per framework:

    errand run --env jax,numpy,torch tests

`errand-vars.py` ( not versioned, read first ) adds the machine with a GPU, if there is one:

    # errand-vars.py
    gpu_host  = "a machine with an NVIDIA card ( driver >= 580 )"
    gpu_store = "errand's store over there, on a disk with room"   # optional: ~/.cache/errand there unsaid

The environments are errand's ( ADR 0044 ): resolved where they run, kept in errand's store, loom itself in `develop`
( installed `-e` from the project's copy, in an overlay ). Over there, each run runs in a place of its own, in that store
( ADR 0046, 0050 ).
"""
import errand

PIP = [ "numpy", "typing_extensions", "pyyaml", "devtools", "ninja", "pytest", "matplotlib" ]


def framework_env( framework, *, host = None, store = None ):
    """`framework` here, or on `host` ( with a GPU: the CUDA stack comes from pip, and loom's pinned nvcc with `loom[cuda]` )."""
    cuda = host is not None
    pip  = [ *PIP, *( [ "jax[cuda13]" ] if cuda and framework == "jax" else [ ] if framework == "numpy" else [ framework ] ) ]
    return errand.Env( [
        *( [ errand.Ssh( host = host ), *( [ errand.Store( store ) ] if store else [ ] ) ] if host else [ ] ),
        errand.Micromamba( f"loom-{ framework }", python = "3.13", pip = pip, develop = [ ".[cuda]" if cuda else "." ],
                           # the derivative kernels need P2280, which Apple's clang does not have
                           packages = [ ] if cuda else [ "clangxx" ] ),
        errand.Vars( { "LOOM_FRAMEWORK": framework, **( { } if cuda else { "LOOM_CXX": "clang++", "LOOM_CXXFLAGS": "-std=c++23" } ) } ),
    ], driver = framework, **( { "cuda": True } if cuda else { } ) )


for framework in ( "jax", "numpy", "torch" ):
    errand.envs[ framework ] = framework_env( framework )

if errand.value( "gpu_host" ):
    for framework in ( "jax", "numpy", "torch", "cupy" ):
        errand.envs[ f"gpu-{ framework }" ] = framework_env( framework, host = errand.value( "gpu_host" ), store = errand.value( "gpu_store" ) )
