#include <cstdlib>  // exit()
#include <stdio.h>
#include <thread>

#include "CycleTimer.h"

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
} WorkerArgs;


extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

// mandelbrotThread() enforces a maximum of 32 worker threads.
static constexpr int kMaxThreads = 32;

// Wall-clock time each worker spent inside workerThreadStart, so the report can
// show the per-thread load balance rather than only the aggregate.
static double gThreadSeconds[kMaxThreads];

//
// workerThreadStart --
//
// Thread entrypoint.
//
// Rows are assigned in an interleaved (strided) pattern: worker t computes rows
// t, t + numThreads, t + 2*numThreads, ... This is lock-free and static - no
// atomics, no mutexes, no dynamic work queue - yet it balances the work far
// better than contiguous blocks, because expensive rows are scattered evenly
// across all workers instead of clustering in one contiguous band.
//
void workerThreadStart(WorkerArgs * const args) {

    const double t0 = CycleTimer::currentSeconds();

    for (int row = args->threadId; row < (int)args->height;
         row += args->numThreads) {
        mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                         args->width, args->height,
                         row, 1, args->maxIterations, args->output);
    }

    gThreadSeconds[args->threadId] = CycleTimer::currentSeconds() - t0;
}

//
// MandelbrotThread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    static constexpr int MAX_THREADS = 32;

    // Both ends must be checked. With numThreads < 1 the initialisation loop
    // below never runs, so args[0] stays uninitialised and the main thread
    // immediately dereferences garbage: `mandelbrot -t 0` used to dump core.
    if (numThreads < 1)
    {
        fprintf(stderr, "Error: threads must be >= 1\n");
        exit(1);
    }

    if (numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", MAX_THREADS);
        exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    for (int i=0; i<numThreads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].threadId = i;
        gThreadSeconds[i] = 0.0;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i=1; i<numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // join worker threads
    for (int i=1; i<numThreads; i++) {
        workers[i].join();
    }

    // Per-thread completion times: equal bars mean the static interleaving
    // balanced the work, one long bar means a straggler.
    for (int i = 0; i < numThreads; i++) {
        printf("[worker %2d] %8.3f ms\n", i, gThreadSeconds[i] * 1000.0);
    }
}
