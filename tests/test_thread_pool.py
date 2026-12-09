import loom
from loom import Axis, RealTensor, ShapeVar
from loom.compilation.FfiCode import FfiCode
from errand import test
from loom.testing import need, host

# THE CPU THREAD POOL ( `cpp/runtime/cpu_thread_pool.cpp` ), from inside a kernel: the real runtime library every kernel links.
# Each worker runs its own virtual threads first, then takes those still free ( affinity, then stealing: the default; plain claiming
# with `SDOT_AFFINE_THREADS=0`, read once per process ), the caller included, and a launch must neither run one twice
# nor return before all are done -- whatever the sizes, whoever launches, and however late a sleeping worker wakes into the next
# launch ( the race that made a worker claim a slot past the end of the last launch with the size of the next one: run twice, and
# the caller waited forever ).

_STRESS = r"""
    using namespace sdot;
    std::atomic<long> failures{ 0 };
    auto launcher = [&]( unsigned seed, int nb_launches ) {
        std::mt19937 rng( seed );
        for ( int l = 0; l < nb_launches; ++l ) {
            const int n = 1 + int( rng() % 64 );
            const int mode = int( rng() % 4 );        // 0: empty, 1: a few µs, 2: uneven, 3: after a pause ( the workers asleep )
            if ( mode == 3 )
                std::this_thread::sleep_for( std::chrono::microseconds( 200 + rng() % 800 ) );
            std::vector<std::atomic<int>> count( n );
            for ( auto &c : count )
                c = 0;
            std::atomic<int> running{ 0 };
            cpu_thread_pool().run_threads( n, [&]( int t ) {
                if ( t < 0 || t >= n ) { ++failures; return; }
                ++running;
                if ( mode == 1 ) { volatile double x = 0; for ( int i = 0; i < 2000; ++i ) x = x + i; }
                if ( mode == 2 && t % 7 == 0 ) std::this_thread::sleep_for( std::chrono::microseconds( 50 ) );
                ++count[ t ];
                --running;
            } );
            if ( running.load() != 0 )
                ++failures;
            for ( auto &c : count )
                if ( c.load() != 1 )
                    ++failures;
        }
    };
    launcher( 1, NB_LAUNCHES );
    std::thread a( launcher, 2, NB_LAUNCHES ), b( launcher, 3, NB_LAUNCHES );    // two launchers at once ( XLA does that )
    a.join();
    b.join();

    // a tiny launch after a pause: the caller does it alone, without waiting for the workers to wake
    double worst = 0;
    for ( int k = 0; k < 20; ++k ) {
        std::this_thread::sleep_for( std::chrono::milliseconds( 3 ) );
        auto s = std::chrono::steady_clock::now();
        cpu_thread_pool().run_threads( 14, []( int ) {} );
        worst = std::max( worst, std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - s ).count() );
    }
    args.outputs.nb_failures.fill_with( queue, double( failures.load() ) );
    args.outputs.worst_us.fill_with( queue, worst );
"""


if test( "every_virtual_thread_runs_once" ):
    need( "cpu" )
    nb_failures = RealTensor[ Axis( ShapeVar( 1 ), name = "num_f" ) ]()       # ( `failures` is a keyword of `ffi_call` )
    worst_us = RealTensor[ Axis( ShapeVar( 1 ), name = "num_w" ) ]()
    loom.ffi_call(
        "test_thread_pool_stress",
        FfiCode.inline( _STRESS.replace( "NB_LAUNCHES", "2000" ),
                        includes = [ "loom/support/kernels/CpuThreadPool.h", "atomic", "chrono", "random", "thread", "vector" ] ),
        nb_failures = loom.out( nb_failures ), worst_us = loom.out( worst_us ) )
    assert float( host( nb_failures.raw ).reshape( -1 )[ 0 ] ) == 0
    # ( milliseconds when the caller waited for sleeping workers; a few µs to a few tens now -- a loose bound for loaded machines )
    worst = float( host( worst_us.raw ).reshape( -1 )[ 0 ] )
    assert worst < 1500, worst


# THE SAME STRESS UNDER THREADSANITIZER, in both modes of the pool ( the mode is read once per process: one program per mode ). A race
# shows here long before it crashes: the first version of the affine mode read the job of a launch before winning a slot of it, a late
# worker got the job of a finished launch, and sdot's tests crashed once in a while -- `every_virtual_thread_runs_once` never failed,
# TSan reported ~30 races on every run. A standalone program built from the runtime's source: a kernel cannot be built with TSan.
_TSAN_MAIN = r"""
#include <loom/support/kernels/CpuThreadPool.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
int main() {
""" + _STRESS.replace( "NB_LAUNCHES", "300" ) \
             .replace( "args.outputs.nb_failures.fill_with( queue, double( failures.load() ) );", 'std::printf( "failures %ld\\n", failures.load() );' ) \
             .replace( "args.outputs.worst_us.fill_with( queue, worst );", "(void) worst;" ) + "\n}\n"


if test( "no_race_under_thread_sanitizer" ):
    import os, subprocess, tempfile
    from pathlib import Path
    from errand import skip
    from loom.compilation.Compiler import find_host_cxx, sysroot_flags
    need( "cpu" )
    cxx = find_host_cxx()
    if os.name == "nt" or cxx is None:
        skip( "no ThreadSanitizer here ( Windows, or no C++ compiler )" )
    root = Path( loom.__file__ ).parent
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path( tmp ) / "stress.cpp", Path( tmp ) / "stress"
        src.write_text( _TSAN_MAIN )
        r = subprocess.run( [ cxx, "-std=c++20", "-O1", "-g", "-fsanitize=thread", *sysroot_flags( cxx ), f"-I{ root / 'include' }",
                              str( src ), str( root / "cpp" / "runtime" / "cpu_thread_pool.cpp" ), "-o", str( exe ), "-pthread" ],
                            capture_output = True, text = True )
        if r.returncode != 0:
            if "sanitize" in r.stderr or "tsan" in r.stderr:
                skip( f"{ cxx } cannot build with -fsanitize=thread", hint = r.stderr.strip().splitlines()[ -1 ][ :200 ] )
            raise AssertionError( r.stderr[ -3000: ] )
        for affine in ( "1", "0" ):
            env = { **os.environ, "SDOT_AFFINE_THREADS": affine, "SDOT_NB_THREADS": "8", "TSAN_OPTIONS": "halt_on_error=1 exitcode=66" }
            r = subprocess.run( [ str( exe ) ], env = env, capture_output = True, text = True, timeout = 600 )
            out = r.stdout + r.stderr
            assert "ThreadSanitizer" not in out and r.returncode == 0, f"SDOT_AFFINE_THREADS={ affine }, exit { r.returncode }:\n{ out[ -3000: ] }"
            assert "failures 0" in out, f"SDOT_AFFINE_THREADS={ affine }:\n{ out[ -2000: ] }"
