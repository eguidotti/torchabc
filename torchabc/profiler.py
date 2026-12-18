"""Device-aware timing for TorchABC.train/eval profiling."""

import time
import torch


class Profiler:
    """Collects per-batch phase timings, using device events when available."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._use_events = device.type in ('cuda', 'mps')
        self._phases: dict[str, list] = {}
        self._last = None

    def _event(self):
        if self._device.type == 'cuda':
            return torch.cuda.Event(enable_timing=True)
        if self._device.type == 'mps':
            return torch.mps.Event(enable_timing=True)
        return None

    def mark(self):
        """Return a marker for the current instant (a device event, or a perf_counter float)."""
        event = self._event()
        if event is not None:
            event.record()
            return event
        return time.perf_counter()

    def reset(self) -> None:
        """Start a new lap sequence from the current instant."""
        self._last = self.mark()

    def lap(self, name: str) -> None:
        """Record elapsed time from the last lap (or reset) to now under `name`, then advance."""
        now = self.mark()
        if self._last is not None:
            self._phases.setdefault(name, []).append((self._last, now))
        self._last = now

    def synchronize(self) -> None:
        """Block until all device work queued so far has completed."""
        if self._device.type == 'cuda':
            torch.cuda.synchronize()
        elif self._device.type == 'mps':
            torch.mps.synchronize()

    def flush(self) -> dict[str, float]:
        """Synchronize once (if using events), average each phase's elapsed seconds, and reset."""
        if self._use_events and any(self._phases.values()):
            self.synchronize()
        result = {}
        for name, pairs in self._phases.items():
            if not pairs:
                continue
            elapsed = [
                (start.elapsed_time(end) / 1000) if self._use_events else (end - start)
                for start, end in pairs
            ]
            result[f'time/{name}'] = sum(elapsed) / len(elapsed)
        self._phases.clear()
        return result
