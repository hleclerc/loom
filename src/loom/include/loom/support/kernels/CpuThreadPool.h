#pragma once

#include "../common_macros.h" // LOOM_EXPORT
#include <atomic>
#include <memory>
#include <condition_variable>
#include <functional>
#include <thread>
#include <vector>
#include <mutex>

namespace sdot {

/// THE process-wide thread pool: a single one, for all the kernels (`cpu_thread_pool()`), in
/// the runtime library `libloom_runtime` that every generated library links. The workers are
/// created at the first launch. Between two launches they SPIN for a while ( `SPIN_US` ), then
/// sleep on a condition variable: a solver that launches thousands of short loops ( the
/// multigrid ) pays a few hundred nanoseconds per launch instead of a futex wake-up of ~10 µs
/// per worker, and a pool at rest costs nothing. The calling thread acts as worker 0, and spins
/// the same way for the end of the others.
///
/// `SDOT_NB_THREADS` sets their number (default: the CPUs the process may run on, which is less
/// than `hardware_concurrency` in a Slurm allocation), `SDOT_PIN_THREADS=1` pins worker `w` to
/// the `w`-th of these CPUs.
///
/// Distribution: `run_threads( T, job )` calls `job( t )` for `t` in `[ 0, T )`. A virtual thread is a
/// contiguous region of the work ( what won in the benchmark of `solvers_des_familles/src/util/parallel.h`,
/// "blocks vs strided": a thread stays in ITS region of space ). AFFINITY, THEN STEALING ( the default
/// since 2026-11-26 ): worker `w` ( the caller is worker 0 ) first runs the virtual threads `w`, `w + W`,
/// ..., always the same ones from one launch to the next, so that an iterative solver finds its slice in
/// the caches of the same core, L3 included; then it takes those still free, so that a worker asleep, late
/// or preempted is not waited for -- a call too small for the workers is done by the caller alone before
/// they wake ( measured on a 14-core Mac: 3-4 ms per launch when the caller waited for sleeping workers,
/// for 20 cells of a few µs ). `SDOT_AFFINE_THREADS=0` goes back to plain claiming: every virtual thread
/// taken, in increasing order, by whichever thread is free first, so that a slice moves from core to core
/// ( node14, 32 threads: the CG + IC(0) iteration of a 3D system of 1e6 unknowns 8.3 ms against 2.2;
/// whole sdot solves 2-11 % slower at 32-64 threads, level at 8 ).
///
/// The implementation is in `loom/cpp/runtime/cpu_thread_pool.cpp`: none of this has to
/// be recompiled with each kernel.
class LOOM_EXPORT CpuThreadPool {
public:
    CpuThreadPool();
    ~CpuThreadPool();

    CpuThreadPool( const CpuThreadPool & ) = delete;
    CpuThreadPool &operator=( const CpuThreadPool & ) = delete;

    /// `job( t )` for each virtual thread `t` of `[ 0, nb_threads )`. Returns when everything is
    /// done. Not reentrant (a `job` does not relaunch the pool).
    void run_threads( int nb_threads, const std::function<void( int )> &job );

    int  nb_workers() const { return _nb_workers; }
    bool pinned    () const { return _pin; }

private:
    void        _run_claimed();                  // runs the virtual threads it can claim in the current launch
    void        _run_affine( int w );            // runs the virtual threads `w`, `w + W`, ... of the current launch, then the free ones
    void        _ensure_workers();
    void        _worker_loop( int w );
    int         _cpu( int w ) const { return _cpus.empty() ? w : _cpus[ w % _cpus.size() ]; }   // where worker `w` is pinned

    std::vector<std::thread>          _workers;
    std::mutex                        _mutex;
    std::condition_variable           _cv_job, _cv_done;
    // atomics: a worker that wakes late reads them while the next launch may be writing them ( its claim then fails )
    std::atomic<const std::function<void( int )> *> _current_job = nullptr;
    // on lines of their own: the idle workers spin on `_launch`, the busy ones claim from `_claim` and count in `_nb_done`
    alignas( 64 ) std::atomic<unsigned long long> _claim  = 0;     // ( generation << 32 ) | the next virtual thread to claim
    std::atomic<unsigned long long>   _limit              = 0;     // ( generation << 32 ) | the number of virtual threads of that launch
    alignas( 64 ) std::atomic<int>    _nb_done            = 0;     // the virtual threads of the current launch that are done
    alignas( 64 ) std::atomic<long>   _launch             = 0;     // ( generation << 16 ) | its number of workers: what the workers wait for
    unsigned long long                _generation         = 0;     // of the current launch ( written by the launcher only )
    alignas( 64 ) int                 _nb_workers         = 1;
    bool                              _pin                = false;
    bool                              _affine             = true;    // `SDOT_AFFINE_THREADS=0`: plain claiming ( see `_run_affine` )
    std::unique_ptr<std::atomic<unsigned long long>[]> _slots;    // `_run_affine`: the launch that claimed each virtual thread
    int                               _nb_slots           = 0;
    std::atomic<bool>                 _stop               = false;
    std::vector<int>                  _cpus;                       // the allowed CPUs, in order ( empty: unknown )
};

/// The process-wide pool, created at the first call, never destroyed (it may still own
/// threads when the process unloads its libraries).
LOOM_EXPORT CpuThreadPool &cpu_thread_pool();

} // namespace sdot
