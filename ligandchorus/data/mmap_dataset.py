"""Read-only flat-binary NumPy memmap pool for low-RAM training across V2.3 and V3."""

import json
from pathlib import Path

import numpy as np
import torch

from .features import extract_48_ligand_context, vectorized_feature_dict


class MmapPool:
    """Memory-mapped flat binary structural dataset (`X/S/Y/Y_t/residue_mask/chain_labels/loss_mask`)."""

    def __init__(self, pool_dir: str | Path, *, max_release_date: str = "", limit: int = 0):
        self.pool_dir = Path(pool_dir).resolve()
        self.header = json.loads((self.pool_dir / "header.json").read_text(encoding="utf-8"))
        self.offsets = np.load(self.pool_dir / "offsets.npy")
        total_L = int(self.offsets[-1, 0])
        total_A = int(self.offsets[-1, 1])

        self.X = np.memmap(self.pool_dir / "X.bin", dtype=np.float32, mode="r", shape=(total_L, 4, 3))
        self.S = np.memmap(self.pool_dir / "S.bin", dtype=np.int8, mode="r", shape=(total_L,))
        self.rm = np.memmap(self.pool_dir / "residue_mask.bin", dtype=np.uint8, mode="r", shape=(total_L,))
        self.cl = np.memmap(self.pool_dir / "chain_labels.bin", dtype=np.int16, mode="r", shape=(total_L,))
        self.lm = np.memmap(self.pool_dir / "loss_mask.bin", dtype=np.uint8, mode="r", shape=(total_L,))
        self.Y = np.memmap(self.pool_dir / "Y.bin", dtype=np.float32, mode="r", shape=(total_A, 3))
        self.Yt = np.memmap(self.pool_dir / "Y_t.bin", dtype=np.uint8, mode="r", shape=(total_A,))

        all_meta = [
            json.loads(line)
            for line in (self.pool_dir / "meta.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(all_meta) != len(self.offsets) - 1:
            raise ValueError(f"MmapPool meta length ({len(all_meta)}) != offsets ({len(self.offsets) - 1})")

        if max_release_date:
            indices = [
                i for i, m in enumerate(all_meta)
                if not (m.get("release_date") and m["release_date"] > max_release_date)
            ]
        else:
            indices = list(range(len(all_meta)))

        if limit > 0 and len(indices) > limit:
            by_L = max(indices, key=lambda i: all_meta[i].get("residues", 0))
            by_A = max(indices, key=lambda i: all_meta[i].get("atoms", 0))
            chosen = [by_L] + ([by_A] if by_A != by_L else [])
            for i in indices:
                if len(chosen) >= limit:
                    break
                if i not in chosen:
                    chosen.append(i)
            indices = chosen

        self.indices = indices
        self.meta = [all_meta[i] for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def fetch_on_device(
        self,
        idx: int,
        device,
        *,
        num_ligand_atoms: int = 25,
        jitter_sigma: float = 0.0,
        generator: torch.Generator | None = None,
        include_ctx48: bool = False,
    ):
        """Return `(feature_dict, loss_mask_bool [1, L], meta)` directly on `device`."""
        raw_i = self.indices[idx]
        m = self.meta[idx]
        r0, a0 = int(self.offsets[raw_i, 0]), int(self.offsets[raw_i, 1])
        r1, a1 = int(self.offsets[raw_i + 1, 0]), int(self.offsets[raw_i + 1, 1])

        X = torch.from_numpy(np.array(self.X[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
        S = torch.from_numpy(np.array(self.S[r0:r1], copy=True)).to(device=device, dtype=torch.long)
        rm = torch.from_numpy(np.array(self.rm[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
        cl = torch.from_numpy(np.array(self.cl[r0:r1], copy=True)).to(device=device, dtype=torch.long)
        lm = torch.from_numpy(np.array(self.lm[r0:r1], copy=True)).to(device=device, dtype=torch.bool).unsqueeze(0)
        Y = torch.from_numpy(np.array(self.Y[a0:a1], copy=True)).to(device=device, dtype=torch.float32)
        Yt = torch.from_numpy(np.array(self.Yt[a0:a1], copy=True)).to(device=device, dtype=torch.long)

        if jitter_sigma > 0.0 and int(m.get("tier") or 0) == 2 and Y.shape[0] > 0:
            Y = Y + jitter_sigma * torch.randn(Y.shape, device=device, dtype=torch.float32, generator=generator)

        feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=num_ligand_atoms)
        if include_ctx48:
            feat["_ctx48"] = extract_48_ligand_context(feat["X"], Y, Yt)
        return feat, lm, m
