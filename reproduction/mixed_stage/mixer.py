"""Deterministic 80/20 cycle mixer with balanced epoch queues and exact resume state."""

import numpy as np


class QuotaCycleMixer:
    """Emit batches of size `batch_size` with exact per-cycle group quotas.

    For 80/20 mixing with batch_size=4 and cycle_steps=5:
      - Every 5 steps (20 slots) contains exactly 16 general slots and 4 enzyme slots.
      - Slot order across the 5-step cycle is randomly shuffled with a dedicated RNG.
      - Each pool draws from an epoch-style permutation queue (reshuffled when exhausted),
        preventing within-batch duplicates and keeping per-structure exposure balanced.
      - Full state (RNG + queues + cycle buffer) serializes cleanly for exact `--resume`.
    """

    def __init__(
        self,
        n_general: int,
        n_enzyme: int,
        *,
        batch_size: int = 4,
        general_slots: int = 16,
        enzyme_slots: int = 4,
        seed: int = 0,
    ):
        if n_general < batch_size or n_enzyme < batch_size:
            raise ValueError(
                f"Both pools need at least batch_size={batch_size} items "
                f"(got general={n_general}, enzyme={n_enzyme})"
            )
        if (general_slots + enzyme_slots) % batch_size != 0:
            raise ValueError("Total cycle slots must be divisible by batch_size")
        self.n_general = int(n_general)
        self.n_enzyme = int(n_enzyme)
        self.batch_size = int(batch_size)
        self.general_slots = int(general_slots)
        self.enzyme_slots = int(enzyme_slots)
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)

        self.gen_queue = self.rng.permutation(self.n_general)
        self.gen_pos = 0
        self.enz_queue = self.rng.permutation(self.n_enzyme)
        self.enz_pos = 0

        self.cycle_slots = []
        self.cycle_pos = 0

    def _refill_cycle(self):
        slots = [0] * self.general_slots + [1] * self.enzyme_slots
        order = self.rng.permutation(len(slots))
        self.cycle_slots = [slots[i] for i in order]
        self.cycle_pos = 0

    def _draw_from_pool(self, group: int, used_in_batch: set) -> int:
        if group == 0:
            if self.gen_pos >= self.n_general:
                self.gen_queue = self.rng.permutation(self.n_general)
                self.gen_pos = 0
            idx = int(self.gen_queue[self.gen_pos])
            if idx in used_in_batch:
                # Swap with the first unused element remaining in the queue
                for swap_pos in range(self.gen_pos + 1, self.n_general):
                    cand = int(self.gen_queue[swap_pos])
                    if cand not in used_in_batch:
                        self.gen_queue[self.gen_pos], self.gen_queue[swap_pos] = (
                            self.gen_queue[swap_pos],
                            self.gen_queue[self.gen_pos],
                        )
                        idx = cand
                        break
                else:
                    raise RuntimeError("Could not draw unique general item for batch")
            self.gen_pos += 1
            return idx
        else:
            if self.enz_pos >= self.n_enzyme:
                self.enz_queue = self.rng.permutation(self.n_enzyme)
                self.enz_pos = 0
            idx = int(self.enz_queue[self.enz_pos])
            if idx in used_in_batch:
                for swap_pos in range(self.enz_pos + 1, self.n_enzyme):
                    cand = int(self.enz_queue[swap_pos])
                    if cand not in used_in_batch:
                        self.enz_queue[self.enz_pos], self.enz_queue[swap_pos] = (
                            self.enz_queue[swap_pos],
                            self.enz_queue[self.enz_pos],
                        )
                        idx = cand
                        break
                else:
                    raise RuntimeError("Could not draw unique enzyme item for batch")
            self.enz_pos += 1
            return idx

    def next_batch(self):
        """Return list of `batch_size` tuples: `(group_name, pool_index)`."""
        if self.cycle_pos >= len(self.cycle_slots):
            self._refill_cycle()
        batch_groups = self.cycle_slots[self.cycle_pos : self.cycle_pos + self.batch_size]
        self.cycle_pos += self.batch_size

        used = {0: set(), 1: set()}
        batch = []
        for g in batch_groups:
            idx = self._draw_from_pool(g, used[g])
            used[g].add(idx)
            batch.append(("general" if g == 0 else "enzyme", idx))
        return batch

    def state_dict(self):
        return {
            "n_general": self.n_general,
            "n_enzyme": self.n_enzyme,
            "batch_size": self.batch_size,
            "general_slots": self.general_slots,
            "enzyme_slots": self.enzyme_slots,
            "seed": self.seed,
            "rng": self.rng.get_state(),
            "gen_queue": self.gen_queue.copy(),
            "gen_pos": self.gen_pos,
            "enz_queue": self.enz_queue.copy(),
            "enz_pos": self.enz_pos,
            "cycle_slots": list(self.cycle_slots),
            "cycle_pos": self.cycle_pos,
        }

    def load_state_dict(self, state):
        for k in ("n_general", "n_enzyme", "batch_size", "general_slots", "enzyme_slots", "seed"):
            if state[k] != getattr(self, k):
                raise ValueError(f"Mixer state mismatch for {k}: {state[k]} != {getattr(self, k)}")
        self.rng.set_state(state["rng"])
        self.gen_queue = np.array(state["gen_queue"], copy=True)
        self.gen_pos = int(state["gen_pos"])
        self.enz_queue = np.array(state["enz_queue"], copy=True)
        self.enz_pos = int(state["enz_pos"])
        self.cycle_slots = list(state["cycle_slots"])
        self.cycle_pos = int(state["cycle_pos"])
