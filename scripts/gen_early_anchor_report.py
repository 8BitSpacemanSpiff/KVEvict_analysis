"""Generate docs/EARLY_ESTABLISHED_ANCHOR_RESULT.md from the analysis output."""
import json
import os
import sys

REPO = "/home/persistent/kvevict/KVEvict_analysis"


def ci(v, nd=3):
    if not v or v.get("point") is None:
        return "NA"
    lo, hi = v.get("ci_low"), v.get("ci_high")
    return f"{v['point']:+.{nd}f}" if lo is None else f"{v['point']:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def main(run_dir):
    s = json.load(open(os.path.join(run_dir, "early_anchor_summary.json")))
    rs = s["rank_stability"]
    L = []
    L.append("# Early-Established Anchor Status — Result\n")
    L.append("Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study\n")
    L.append(f"- Capture: `{s['capture_run']}` · oracle: `{s['oracle_run']}` · {s['n_docs']} docs · "
             f"eval: **{s['eval_scored']}** · generation: **{s['generation']}**.")
    L.append("- Co-primary **Euclidean** (radial) and **angular** (OpenLLaMA cosine-to-anchor "
             "replication) distance-from-anchor status; PRIMARY = context anchor.\n")

    L.append("## §8 Rank stability (adjacent-layer, median over KV heads)\n")
    L.append(f"- **Euclidean: {rs['verdict_euclidean']}** — median adjacent ρ = {rs['median_adjacent_E']:.3f}, "
             f"min adjacent ρ = {rs['min_adjacent_E']:.3f} (thresholds: SUPPORTED ≥0.70 & no pair <0.50).")
    L.append(f"- **Angular: {rs['verdict_angular']}** — median adjacent ρ = {rs['median_adjacent_A']:.3f}, "
             f"min adjacent ρ = {rs['min_adjacent_A']:.3f}.\n")
    L.append("| adj pair (ℓ→ℓ+1) | Euclidean ρ | angular ρ |")
    L.append("|---|---|---|")
    for l in sorted(rs["adjacent_E"], key=int):
        L.append(f"| {l}→{int(l)+1} | {ci(rs['adjacent_E'][l])} | {ci(rs['adjacent_A'][l])} |")
    L.append("")

    L.append("## §9 Early-layer sufficiency (ρ(R_layer, importance_m); Δ_suff = ρ_0m − ρ_mm)\n")
    L.append("| m | ρ(R₀,I_m) mass | ρ(R_m,I_m) mass | Δ_suff mass | ρ(R₀,I_m) oracle | ρ(R_m,I_m) oracle | Δ_suff oracle |")
    L.append("|---|---|---|---|---|---|---|")
    for m, d in s["early_sufficiency"].items():
        L.append(f"| {m} | {ci(d['rhoE_0_m_mass'])} | {ci(d['rhoE_m_m_mass'])} | {ci(d['dsuffE_mass'])} | "
                 f"{ci(d['rhoE_0_m_oracle'])} | {ci(d['rhoE_m_m_oracle'])} | {ci(d['dsuffE_oracle'])} |")
    L.append("\n> Oracle-based sufficiency is **PROVISIONAL**: " + s["oracle_split_gate"] + "\n")

    L.append("## §12 One-block absorption (controlled ρ(mass, toward-anchor movement | R, position))\n")
    L.append(f"- Euclidean pooled: {ci(s['absorption']['E_pooled'], 4)}")
    L.append(f"- Angular pooled: {ci(s['absorption']['A_pooled'], 4)}")
    L.append("- Positive ⇒ attention-associated inward movement; ~0 ⇒ no detectable absorption; "
             "negative ⇒ outward. Observational only.\n")

    L.append("## §10 Prefill received-mass split stability (odd vs even queries, opportunity-normalized)\n")
    L.append(f"- odd/even Spearman: {ci(s['oddeven_received_mass_stability'])} "
             "(interpretable ≥0.80 / noisy 0.60–0.80 / do-not-use <0.60).")
    L.append(f"- Decode-oracle self-split gate: {s['oracle_split_gate']}\n")

    L.append("## §11 Frequency / lexical association\n")
    L.append(f"- ρ(log-frequency, Euclidean status) pooled: {ci(s['frequency_association']['E_pooled'])}; "
             f"angular: {ci(s['frequency_association']['A_pooled'])}.")
    r = s["rho_R_importance"]
    L.append(f"- ρ(status, importance): raw {ci(r['raw'])}; | frequency {ci(r['given_freq'])}; "
             f"| frequency+position {ci(r['given_freq_pos'])}.")
    L.append("- Held-out token-identity repeatability (predict a token id's status in held-out docs "
             "from its training-doc mean):")
    L.append("\n| layer | held-out Spearman | coverage | n_pred |")
    L.append("|---|---|---|---:|")
    for k, v in s["heldout_token_repeatability"].items():
        sp = f"{v['heldout_spearman']:+.3f}" if v["heldout_spearman"] is not None else "NA"
        L.append(f"| {k} | {sp} | {v['coverage']:.3f} | {v['n_pred']} |")
    L.append("")

    L.append("## §13 Cone profile (exact mean pairwise cosine, mean over heads) & §14 middle-vs-edge\n")
    L.append("| layer | cone |")
    L.append("|---|---|")
    for l, v in list(s["cone_by_layer"].items())[::4]:      # every 4th layer for brevity
        L.append(f"| {l} | {ci(v)} |")
    L.append(f"\n- Middle-vs-edge adjacent-stability contrast S_E = {s['middle_vs_edge_stability_E']:+.4f} "
             "(pre-registered; positive ⇒ middle layers more stable).\n")

    L.append("## Conclusions — split verdict\n")
    ve, va = rs["verdict_euclidean"], rs["verdict_angular"]
    adjE = rs["adjacent_E"]
    early_bad = [f"{l}→{int(l)+1} ({adjE[l]['point']:+.2f})" for l in sorted(adjE, key=int)[:3]]
    held0 = s["heldout_token_repeatability"].get("layer0", {}).get("heldout_spearman")
    dsuff = [s["early_sufficiency"][m]["dsuffE_mass"]["point"] for m in s["early_sufficiency"]]
    L.append(f"- **Early-ESTABLISHED-and-carried-forward: NOT supported.** Rank stability is Euclidean "
             f"**{ve}** / angular **{va}**, but the instability is concentrated in the FIRST layers "
             f"(adjacent ρ: {', '.join(early_bad)}) — the status is REORGANIZED over layers 0–3, not "
             "fixed at layer 0. And Δ_suff is NEGATIVE for every deep layer "
             f"(mass {min(dsuff):+.2f}…{max(dsuff):+.2f}): layer-0 status predicts deep importance WORSE "
             "than the same-layer status, i.e. establishment is deeper, not earliest.")
    L.append(f"- **Lexical, but transient.** **Layer-0 anchor status is strongly lexical but transient. "
             "It is substantially reorganized in layers 0–3, while a more stable and importance-relevant "
             f"status appears deeper.** (Held-out token-identity repeatability at layer 0 = {held0:+.2f}, "
             "decaying in middle layers.)")
    L.append(f"- **No evidence for received-attention absorption: received-attention mass does not predict "
             "one-block movement toward the anchor after starting-rank and position controls.** Controlled "
             f"ρ ≈ 0 (Euclidean {ci(s['absorption']['E_pooled'],3)}, angular {ci(s['absorption']['A_pooled'],3)}); "
             f"the odd/even received-mass split gate is clean ({ci(s['oddeven_received_mass_stability'],2)}).")
    L.append(f"- **Net:** the *lexical* claim holds only at layer 0 and does not carry forward; the "
             "*early-established* (layer-0 → carried-forward) claim is NOT supported; and there is no "
             "evidence for attention-driven absorption. The stable, importance-relevant status emerges "
             f"deeper (middle-vs-edge stability contrast S_E = {s['middle_vs_edge_stability_E']:+.2f}). "
             "**Decode-oracle sufficiency rows remain explicitly PROVISIONAL — the decode-query "
             "self-split gate (§10) is unavailable.**")
    L.append("\n### Eval status\n- No generation, no eval "
             f"(`eval_scored={s['eval_scored']}`, `generation={s['generation']}`). Eval remains locked.")

    out = os.path.join(REPO, "docs", "EARLY_ESTABLISHED_ANCHOR_RESULT.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
