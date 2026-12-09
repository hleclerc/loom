// The process-wide thread pool -- see `loom/support/kernels/CpuThreadPool.h`.
#include <loom/support/kernels/CpuThreadPool.h>
#include <chrono>
#include <cstdlib>
#if defined( __x86_64__ ) || defined( _M_X64 )
#include <immintrin.h>
#endif

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace sdot {

/// HOW LONG A THREAD SPINS before it sleeps: the workers waiting for the next launch, the caller waiting for the end of a
/// launch. Long enough to bridge the gap between two loops of a solver ( a few µs ), short enough that a pool between two
/// calls of the user's program goes back to sleep at once. `SDOT_SPIN_US` overrides it ( 0: always sleep ).
static double spin_seconds() {
    static const double s = [] { const char *e = std::getenv( "SDOT_SPIN_US" ); return ( e ? std::atof( e ) : 100.0 ) * 1e-6; }();
    return s;
}

static inline void cpu_relax() {
#if defined( __x86_64__ ) || defined( _M_X64 )
    _mm_pause();
#elif defined( __aarch64__ )
    asm volatile( "yield" );
#endif
}

/// spins until `ready()` or `spin_seconds()` have passed; true if `ready()`
template<class F> static bool spin_until( F &&ready ) {
    if ( ready() ) return true;
    const double limit = spin_seconds();
    if ( limit <= 0 ) return false;
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    for ( int k = 1; ; ++k ) {
        cpu_relax();
        if ( ready() ) return true;
        if ( k % 64 == 0 && std::chrono::duration<double>( clock::now() - t0 ).count() > limit ) return false;
    }
}

CpuThreadPool::CpuThreadPool() {
    // The CPUs the process may run on: a Slurm allocation gives a few cores of a larger node, and
    // `hardware_concurrency` counts them all ( oversubscription ), while pinning to CPU `w` lands
    // outside the allocation ( `pthread_setaffinity_np` then fails, and the worker floats ).
#ifdef __linux__
    cpu_set_t allowed;
    if ( sched_getaffinity( 0, sizeof( allowed ), &allowed ) == 0 )
        for ( int c = 0; c < CPU_SETSIZE; ++c )
            if ( CPU_ISSET( c, &allowed ) )
                _cpus.push_back( c );
#endif
    _nb_workers = 0;
    if ( const char *env = std::getenv( "SDOT_NB_THREADS" ) )
        _nb_workers = std::atoi( env );
    if ( _nb_workers <= 0 )
        _nb_workers = _cpus.empty() ? int( std::thread::hardware_concurrency() ) : int( _cpus.size() );
    if ( _nb_workers <= 0 )
        _nb_workers = 1;
    if ( const char *env = std::getenv( "SDOT_PIN_THREADS" ) )
        _pin = std::atoi( env ) != 0;
    if ( const char *env = std::getenv( "SDOT_AFFINE_THREADS" ) )
        _affine = std::atoi( env ) != 0;
}

CpuThreadPool::~CpuThreadPool() {
    {
        std::lock_guard<std::mutex> lock( _mutex );
        _stop = true;
        _launch.store( ( ( _launch.load( std::memory_order_relaxed ) >> 16 ) + 1 ) << 16 | _nb_workers, std::memory_order_release );
    }
    _cv_job.notify_all();
    for ( auto &th : _workers )
        th.join();
}

/// One launch at a time: the pool holds ONE job ( `_current_job`, `_claim`, `_nb_done`, `_launch` ), and several threads may launch
/// it at once -- XLA runs independent custom calls of one program on its own threads ( measured: two adjoints of a `jax.jit`
/// waited forever, each worker having taken the other's generation ). The callers queue here; a job still never relaunches
/// the pool ( not reentrant ).
static std::mutex &launch_mutex() {
    static std::mutex m;
    return m;
}

void CpuThreadPool::run_threads( int nb_threads, const std::function<void( int )> &job ) {
    if ( nb_threads <= 0 )
        return;
    const int W = std::min( nb_threads, _nb_workers );
    if ( W == 1 ) {
        for ( int t = 0; t < nb_threads; ++t )
            job( t );
        return;
    }
    std::lock_guard<std::mutex> launch( launch_mutex() );
    _ensure_workers();

    // the job is written BEFORE the claim word and the launch move ( release ): whoever claims a virtual thread of this
    // generation sees the job. The launch is moved under the mutex so that a worker going to sleep cannot miss it; it carries
    // `W`, and only the workers below `W` come to claim -- a small loop on a node of 128 cores wakes a few of them.
    _current_job.store( &job, std::memory_order_relaxed );
    _nb_done.store( 0, std::memory_order_relaxed );
    ++_generation;
    // the size of the launch FIRST, tagged with its generation: a claim is made only when the claim word and the limit are of the
    // same launch ( a worker that read the size of the next launch with the claim word of the last one claimed a slot past the end
    // of the last one -- run twice, and the count of the launch overshot: the caller waited forever )
    _limit.store( _generation << 32 | ( unsigned long long ) nb_threads, std::memory_order_relaxed );
    _claim.store( _generation << 32, std::memory_order_release );
    {
        std::lock_guard<std::mutex> lock( _mutex );
        _launch.store( ( ( _launch.load( std::memory_order_relaxed ) >> 16 ) + 1 ) << 16 | W, std::memory_order_release );
    }
    _cv_job.notify_all();

    // The calling thread claims too. With pinning on it must sit on the first allowed CPU like the workers sit on theirs:
    // left floating it can share a core with a worker's hyperthread sibling ( measured: a bimodal +45 % on a 3D diagram ).
    // Its mask is restored afterwards: it is the user's thread, not ours.
#ifdef __linux__
    cpu_set_t previous;
    const bool pinned = _pin && sched_getaffinity( 0, sizeof( previous ), &previous ) == 0;
    if ( pinned ) {
        cpu_set_t set;
        CPU_ZERO( &set );
        CPU_SET( _cpu( 0 ), &set );
        sched_setaffinity( 0, sizeof( set ), &set );
    }
#endif
    if ( _affine ) _run_affine( 0 ); else _run_claimed();
#ifdef __linux__
    if ( pinned )
        sched_setaffinity( 0, sizeof( previous ), &previous );
#endif

    // everything is claimed: wait for the virtual threads still running elsewhere ( none when the workers were asleep )
    auto done = [&] { return _nb_done.load( std::memory_order_acquire ) == nb_threads; };
    if ( ! spin_until( done ) ) {
        std::unique_lock<std::mutex> lock( _mutex );
        _cv_done.wait( lock, done );
    }
    _current_job.store( nullptr, std::memory_order_relaxed );
}

void CpuThreadPool::_run_claimed() {
    for ( ;; ) {
        // the claim word, then the limit: the limit is written before the claim word ( which releases it ), so a claim word of
        // launch `g` is read with a limit of `g` or later. Of the same launch, the slot is claimed if it exists; of different ones,
        // the claim word is stale ( the next launch is being written ): read again. A claim that succeeds is of a launch still
        // running -- the next one starts only when every slot of this one is claimed AND done -- so its job is the current one.
        unsigned long long c = _claim.load( std::memory_order_acquire );
        const unsigned long long lim = _limit.load( std::memory_order_acquire );
        if ( ( c >> 32 ) != ( lim >> 32 ) ) {
            cpu_relax();
            continue;
        }
        const int n = int( lim & 0xffffffffull );
        const int t = int( c & 0xffffffffull );
        if ( t >= n )
            return;
        if ( ! _claim.compare_exchange_weak( c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire ) )
            continue;
        ( *_current_job.load( std::memory_order_relaxed ) )( t );
        // the last one done wakes the caller if it sleeps ( under the mutex: it cannot miss the notification )
        if ( _nb_done.fetch_add( 1, std::memory_order_acq_rel ) + 1 == n ) {
            std::lock_guard<std::mutex> lock( _mutex );
            _cv_done.notify_one();
        }
    }
}

/// AFFINITY, THEN STEALING ( the default since 2026-11-26; `SDOT_AFFINE_THREADS=0`: `_run_claimed` ). Worker `w` first runs the virtual threads `w`, `w + W`, ...,
/// as a fixed rank does: a solver that sweeps the same arrays launch after launch ( an iterative solve ) finds its slice in the caches of
/// the same core, L3 included -- claimed by whichever thread is free first, the slices moved from core to core ( node14, CG + IC(0), 3D
/// 1e6, 32 threads: 8.3 -> 2.2 ms per iteration ). Then it takes the virtual threads still free, so that a late or preempted worker is not
/// waited for. A slot is claimed by moving its word from an older launch to this one.
///
/// THE JOB IS READ ONLY ONCE A SLOT IS WON. A worker that wakes late may find its launch over ( the others took its slots ): the caller
/// has then reset `_current_job`, or published the next one -- dereferenced at once, it crashed ( segmentation fault in sdot's tests,
/// 2026-11-26 ). The generation comes from the claim word ( acquire: it is released after the job is written ), and a slot won for it
/// means that launch is not over, so `_current_job` is still its job.
void CpuThreadPool::_run_affine( int w ) {
    unsigned long long lim;
    for ( ;; ) {                                            // the claim word and the limit of the same launch, as `_run_claimed`
        const unsigned long long c = _claim.load( std::memory_order_acquire );
        lim = _limit.load( std::memory_order_acquire );
        if ( ( c >> 32 ) == ( lim >> 32 ) ) break;
        cpu_relax();
    }
    const unsigned long long g = lim >> 32;
    const int n = int( lim & 0xffffffffull );
    if ( n > _nb_slots ) { _run_claimed(); return; }        // ( not prepared for so many: the plain claim )
    const int W = std::min( n, _nb_workers );
    auto take = [&]( int t ) {
        unsigned long long v = _slots[ t ].load( std::memory_order_relaxed );
        while ( v < g )
            if ( _slots[ t ].compare_exchange_weak( v, g, std::memory_order_acq_rel, std::memory_order_relaxed ) ) {
                ( *_current_job.load( std::memory_order_relaxed ) )( t );
                if ( _nb_done.fetch_add( 1, std::memory_order_acq_rel ) + 1 == n ) {
                    std::lock_guard<std::mutex> lock( _mutex );
                    _cv_done.notify_one();
                }
                return;
            }
    };
    for ( int t = w; t < n; t += W ) take( t );            // its own
    for ( int k = 1; k < n; ++k ) take( ( w + k ) % n );   // the others', still free
}

void CpuThreadPool::_ensure_workers() {
    if ( ! _workers.empty() )
        return;
    _nb_slots = std::max( 1024, 4 * _nb_workers );          // ( allocated once: a late worker may still scan the slots of the last launch )
    _slots.reset( new std::atomic<unsigned long long>[ _nb_slots ] );
    for ( int t = 0; t < _nb_slots; ++t ) _slots[ t ].store( 0, std::memory_order_relaxed );
    _workers.reserve( _nb_workers - 1 );
    for ( int w = 1; w < _nb_workers; ++w )
        _workers.emplace_back( [this,w] { _worker_loop( w ); } );
}

void CpuThreadPool::_worker_loop( int w ) {
    if ( _pin ) {
#ifdef __linux__
        cpu_set_t set;
        CPU_ZERO( &set );
        CPU_SET( _cpu( w ), &set );
        pthread_setaffinity_np( pthread_self(), sizeof( set ), &set );
#endif
    }
    long seen = 0;
    for ( ;; ) {
        auto launched = [&] { return _launch.load( std::memory_order_acquire ) != seen; };
        if ( ! spin_until( launched ) ) {
            std::unique_lock<std::mutex> lock( _mutex );
            _cv_job.wait( lock, launched );
        }
        seen = _launch.load( std::memory_order_acquire );
        if ( _stop.load( std::memory_order_acquire ) )
            return;
        const int W = int( seen & 0xffff );
        if ( w >= W )
            continue;           // not called to this launch
        if ( _affine ) _run_affine( w ); else _run_claimed();   // ( claimed: nothing left when it wakes late, the others did it )
    }
}

CpuThreadPool &cpu_thread_pool() {
    static CpuThreadPool &pool = *new CpuThreadPool();
    return pool;
}

} // namespace sdot
