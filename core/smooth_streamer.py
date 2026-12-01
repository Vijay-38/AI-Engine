"""
Fluid Token Streamer & Cadence Pacer for MyAi Engine
====================================================
Transforms bursty, jerky neural token streams (especially from speculative decoding
or disk-streamed forward passes) into a buttery-smooth, human-paced reading experience.

Features:
  1. Jitter Elimination: Smooths the inter-token delay variations (0.8s stalls vs 10ms bursts).
  2. Leaky-Bucket Cadence Pacing: Renders tokens at consistent, customizable reading rates (e.g. 20-35 ms/token).
  3. Pipelined Asynchronous Output: Decouples compute bursts from display rendering,
     allowing next token computation to overlap seamlessly with terminal/UI drawing.
"""

import sys
import time
import queue
import threading
from typing import Generator, Iterator, Optional, Any, Callable


class FluidTokenStreamer:
    """
    Asynchronous token pacing buffer that eliminates stutter, burst dumping,
    and long inter-token latency spikes.
    """
    def __init__(
        self,
        target_token_delay_ms: float = 18.0,
        min_token_delay_ms: float = 6.0,
        max_buffer_size: int = 64,
        auto_catchup: bool = True
    ):
        self.target_delay = target_token_delay_ms / 1000.0
        self.min_delay = min_token_delay_ms / 1000.0
        self.max_buffer_size = max_buffer_size
        self.auto_catchup = auto_catchup
        self._queue: queue.Queue = queue.Queue(maxsize=max_buffer_size)
        self._done_sentinel = object()
        self._stop_event = threading.Event()
        self.total_tokens_emitted = 0
        self.first_token_time: Optional[float] = None
        self.start_time: Optional[float] = None

    def push(self, token: str):
        """Pushes a generated token into the smoothing buffer."""
        if self.start_time is None:
            self.start_time = time.perf_counter()
        self._queue.put(token)

    def close(self):
        """Marks stream completion."""
        self._queue.put(self._done_sentinel)

    def stream_smooth(self, token_generator: Iterator[str]) -> Generator[str, None, None]:
        """
        Wraps any bursty token generator and yields tokens with silky-smooth cadence.
        Automatically scales cadence:
          - If the generator is slow: catches up gently without sudden pauses.
          - If the generator delivers a burst (speculative K-tokens): paces the delivery
            so the user experiences a continuous, rhythmic reading flow.
        """
        self.start_time = time.perf_counter()
        self.total_tokens_emitted = 0
        self._stop_event.clear()

        # Producer thread feeds the queue from the underlying generator
        def producer():
            try:
                for chunk in token_generator:
                    if self._stop_event.is_set():
                        break
                    # Use timeout loop to prevent indefinite deadlock on full queue if consumer exits
                    while not self._stop_event.is_set():
                        try:
                            self._queue.put(chunk, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as e:
                try:
                    self._queue.put(f"[Stream Exception: {e}]", timeout=0.5)
                except queue.Full:
                    pass
            finally:
                try:
                    self._queue.put(self._done_sentinel, timeout=0.5)
                except queue.Full:
                    pass

        prod_thread = threading.Thread(target=producer, daemon=True)
        prod_thread.start()

        # Consumer loop: smooth pacing
        last_yield_time = time.perf_counter()
        try:
            while True:
                # If queue has many tokens queued (e.g. after speculative burst),
                # speed up slightly so we don't lag behind generation
                q_depth = self._queue.qsize()
                if self.auto_catchup and q_depth > 12:
                    current_delay = self.min_delay
                elif self.auto_catchup and q_depth > 5:
                    current_delay = (self.target_delay + self.min_delay) / 2.0
                else:
                    current_delay = self.target_delay

                try:
                    # Short poll to stay responsive while producer is generating heavy models (e.g. 14B prefill)
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if not prod_thread.is_alive() and self._queue.empty():
                        break
                    # Guard against extreme hung backend (10 minutes)
                    if (time.perf_counter() - self.start_time) > 600.0:
                        sys.stderr.write("\n[Stream Telemetry] Generation exceeded 600s ceiling.\n")
                        break
                    continue

                if item is self._done_sentinel:
                    break

                if self.first_token_time is None:
                    self.first_token_time = time.perf_counter() - self.start_time

                # Smooth pacing sleep
                elapsed_since_last = time.perf_counter() - last_yield_time
                wait_needed = current_delay - elapsed_since_last
                if wait_needed > 0:
                    time.sleep(wait_needed)

                self.total_tokens_emitted += 1
                last_yield_time = time.perf_counter()
                yield item
        finally:
            self._stop_event.set()
            prod_thread.join(timeout=0.5)

    @property
    def ttft_ms(self) -> float:
        """Time To First Token in milliseconds."""
        return (self.first_token_time or 0.0) * 1000.0

    @property
    def effective_tok_per_sec(self) -> float:
        """Actual perceived tokens per second delivered to user."""
        if not self.start_time or self.total_tokens_emitted == 0:
            return 0.0
        total_time = max(time.perf_counter() - self.start_time, 1e-4)
        return self.total_tokens_emitted / total_time
