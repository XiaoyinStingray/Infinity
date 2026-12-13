"""Emit the bpp / LPIPS / t-LPIPS table for r03 eval dirs (dev helper)."""
import json
import os
import sys


def rows(root: str) -> list[tuple]:
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        meta = os.path.join(d, "meta.json")
        mets = os.path.join(d, "metrics_eval.json")
        if not os.path.isfile(mets):
            mets = os.path.join(d, "metrics.json")
        if not os.path.isfile(meta):
            continue
        m = json.load(open(meta))
        s = json.load(open(mets)) if os.path.isfile(mets) else {}
        clip, _, k = name.rpartition("_k")
        out.append((clip, int(k), m.get("rate_bpp_ideal"), m.get("nominal_bpp"),
                    m.get("bitstream_bytes"), s.get("lpips"), s.get("t_lpips"),
                    s.get("psnr"), m.get("acc_copy_tx"), m.get("p_copy"),
                    m.get("entropy_coder"), m.get("acc_ref_tx"),
                    s.get("copy_prev_lpips")))
    return out


def main() -> int:
    base, gate = sys.argv[1], sys.argv[2]
    b = {(c, k): r for c, k, *r in rows(base)}
    g = {(c, k): r for c, k, *r in rows(gate)}
    print("| clip | k_tx | bpp_ideal | nominal_bpp | bytes | base LPIPS | r03 LPIPS | Δ | "
          "base t-LPIPS | r03 t-LPIPS | acc_copy_tx | p_copy | coder | acc_ref_tx | copy_prev |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(set(b) | set(g)):
        c, k = key
        br, gr = b.get(key), g.get(key)
        bl = f"{br[3]:.4f}" if br and br[3] is not None else "—"
        gl = f"{gr[3]:.4f}" if gr and gr[3] is not None else "—"
        bt = f"{br[4]:.4f}" if br and br[4] is not None else "—"
        gt = f"{gr[4]:.4f}" if gr and gr[4] is not None else "—"
        d = (f"{100 * (gr[3] - br[3]) / br[3]:+.1f}%" if br and gr and br[3] and gr[3] else "—")
        bpp = f"{gr[1]:.5f}" if gr else (f"{br[1]:.5f}" if br else "—")
        nom = f"{gr[2]:.5f}" if gr else (f"{br[2]:.5f}" if br else "—")
        byt = f"{gr[0]}" if gr else (f"{br[0]}" if br else "—")
        acc = f"{gr[7]:.3f}" if gr and len(gr) > 7 and gr[7] is not None else "—"
        pcop = f"{gr[8]:.3f}" if gr and len(gr) > 8 and gr[8] is not None else "—"
        cod = gr[9] if gr and len(gr) > 9 and gr[9] else "raw"
        ref = f"{gr[10]:.3f}" if gr and len(gr) > 10 and gr[10] is not None else "—"
        cpv = f"{gr[11]:.4f}" if gr and len(gr) > 11 and gr[11] is not None else "—"
        print(f"| {c} | {k} | {bpp} | {nom} | {byt} | {bl} | {gl} | {d} | {bt} | {gt} | "
              f"{acc} | {pcop} | {cod} | {ref} | {cpv} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
