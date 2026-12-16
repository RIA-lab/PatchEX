"""Figure: residue attribution with the predicted functional sites, damage warnings and conservation marked."""
import numpy as np
C_POS, C_NEG = "#D55E00", "#0072B2"          # colour-blind-safe diverging pair: raises / lowers the optimum of the query relative to the reference
C_CAT, C_BIND, C_DMG, C_GREY = "#CC79A7", "#009E73", "#000000", "#8a8a8a"
def attribution_figure(res, path, title="query", per_row=300, dpi=170):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    df = res.residues; L = len(df); has_att = "attribution" in df; has_cons = "conservation_jsd" in df; nrow = int(np.ceil(L / per_row)); per_row = int(np.ceil(L / nrow))
    npan = 1 + int(has_att) + int(has_cons); hr = ([2.2] if has_att else []) + [1.4] + ([0.9] if has_cons else [])
    fig, axs = plt.subplots(nrow * npan, 1, figsize=(11, (2.0 * npan + 0.3) * nrow + 1.1), gridspec_kw=dict(height_ratios=hr * nrow), squeeze=False); axs = axs[:, 0]
    unit = res.optimum_unit; w = res.warning; wt = w["summary"]["text"] if w.get("summary") else ""
    head = f"{title}   |   predicted {res.optimum_name}: {res.optimum:.2f} {unit if unit != 'pH' else ''}".rstrip()
    if has_att: head += f"   |   reference: opt difference {res.attribution['predicted_difference_opt']:+.2f}, identity {res.attribution['identity_pct']:.0f}%"
    fig.suptitle(head, fontsize=11, x=0.01, ha="left", y=0.995)
    pos = df.pos.values; cat = df.predicted_site.values == "catalytic"; bind = df.predicted_site.values == "binding"; dmg = df.damage_tier.values != ""
    for r in range(nrow):
        lo, hi = r * per_row, min(L, (r + 1) * per_row); sl = slice(lo, hi); x = pos[sl]; k = r * npan; ax_i = 0
        if has_att:
            ax = axs[k + ax_i]; ax_i += 1; a = df.attribution.values[sl]; lim = max(np.abs(df.attribution.values).max(), 1e-9) * 1.25
            ax.bar(x, a, width=1.0, color=np.where(a >= 0, C_POS, C_NEG), linewidth=0); ax.axhline(0, color=C_GREY, lw=0.6); ax.set_ylim(-lim, lim); ax.set_xlim(lo + 0.5, hi + 0.5)
            ax.set_ylabel(f"attribution\n({unit if unit != 'pH' else 'pH'})", fontsize=8)
            m = cat[sl]; ax.scatter(x[m], np.full(m.sum(), lim * 0.93), marker="v", s=22, color=C_CAT, zorder=3, linewidths=0)
            m = bind[sl]; ax.scatter(x[m], np.full(m.sum(), lim * 0.93), marker="D", s=14, color=C_BIND, zorder=3, linewidths=0)
            m = dmg[sl]; ax.scatter(x[m], np.full(m.sum(), -lim * 0.93), marker="X", s=36, color=C_DMG, zorder=4, linewidths=0)
            if "aligned_to_reference" in df:
                un = ~df.aligned_to_reference.values[sl]; ax.fill_between(x, -lim, lim, where=un, color=C_GREY, alpha=0.10, linewidth=0, step="mid")
        ax = axs[k + ax_i]; ax_i += 1; ax.plot(x, df.p_catalytic.values[sl], color=C_CAT, lw=1.2); ax.plot(x, df.p_binding.values[sl], color=C_BIND, lw=1.2); ax.axhline(res.sites["threshold"], color=C_GREY, lw=0.6, ls="--")
        ax.set_ylim(0, 1.02); ax.set_xlim(lo + 0.5, hi + 0.5); ax.set_ylabel("site\nprobability", fontsize=8)
        if has_cons:
            ax2 = axs[k + ax_i]; ax_i += 1; ax2.fill_between(x, df.conservation_jsd.values[sl], color=C_GREY, alpha=0.7, linewidth=0, step="mid"); ax2.set_xlim(lo + 0.5, hi + 0.5); ax2.set_ylabel("conservation\n(JSD)", fontsize=8)
        for a_ in axs[k:k + npan]:
            a_.tick_params(labelsize=7); a_.spines[["top", "right"]].set_visible(False)
        axs[k + npan - 1].set_xlabel("residue position", fontsize=8)
    h = [Line2D([], [], marker="v", ls="", color=C_CAT, label="predicted catalytic site"), Line2D([], [], marker="D", ls="", color=C_BIND, label="predicted binding site"), Line2D([], [], marker="X", ls="", color=C_DMG, markersize=8, label="warning: possibly damaged site")]
    if has_att: h += [Line2D([], [], marker="s", ls="", color=C_POS, label="raises the optimum vs reference"), Line2D([], [], marker="s", ls="", color=C_NEG, label="lowers the optimum vs reference"), Line2D([], [], marker="s", ls="", color=C_GREY, alpha=0.3, label="not aligned to reference")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7.5, frameon=False); fig.tight_layout(rect=(0, 0.06, 1, 0.97)); fig.savefig(path, dpi=dpi); plt.close(fig); return path
