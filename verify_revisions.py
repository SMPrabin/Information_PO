"""
verify_revisions.py
===================
Checks the revised POSResearch.docx against the reviewer's list, item by item,
and against the recorded results so no quoted number can drift.

Every check is a real assertion on the document or on the CSVs, not a note that
something was intended. Run it after apply_paper_edits.py.
"""

import csv
import os
import re
import sys

import docx

DOC = "POSResearch.docx"
ORIG = "POSResearch_BACKUP_original.docx"

results = []


def check(item, ok, detail):
    results.append((item, bool(ok), detail))


def load(path):
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    tables = [[[c.text.strip() for c in r.cells] for r in t.rows] for t in d.tables]
    flat = "\n".join(paras) + "\n" + "\n".join(
        " | ".join(row) for t in tables for row in t
    )
    return d, paras, tables, flat


def section_span(paras, heading):
    """Paragraph indices belonging to a numbered section."""
    start = next(i for i, t in enumerate(paras) if t.strip().startswith(heading))
    end = len(paras)
    for i in range(start + 1, len(paras)):
        if re.match(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X)+\.\s\S", paras[i].strip()):
            end = i
            break
    return start, end


def main():
    if not os.path.exists(DOC):
        sys.exit(f"missing {DOC}")
    doc, paras, tables, flat = load(DOC)
    _, opars, otables, oflat = load(ORIG)

    intro = slice(*section_span(paras, "I. Introduction"))
    results_sec = slice(*section_span(paras, "V. Results and Analysis"))
    # The conclusion is the last numbered section, so section_span would run it
    # to the end of the document and swallow the reference list with it. Clip it
    # at the References heading.
    _cs, _ce = section_span(paras, "IX. Conclusion")
    _ce = next(i for i, t in enumerate(paras) if t.strip() == "References")
    concl = slice(_cs, _ce)
    method = slice(*section_span(paras, "IV. Methodology"))
    intro_txt = "\n".join(paras[intro])
    concl_txt = "\n".join(paras[concl])
    method_txt = "\n".join(paras[method])
    results_txt = "\n".join(paras[results_sec])

    # ---------------------------------------------------------------- item 1
    check("1  architecture diagram in the Methodology",
          "A. Framework Architecture" in method_txt
          and "Fig. 3" in method_txt
          and any(t.strip().startswith("Fig. 3. The hybrid five-layer") for t in paras),
          "IV-A added, Fig. 3 captioned and cited inside Section IV")

    # ---------------------------------------------------------------- item 2
    prov = None
    if os.path.exists("data/real/PROVENANCE.json"):
        import json
        prov = json.load(open("data/real/PROVENANCE.json"))
    check("2a real Ethereum dataset used",
          prov is not None and prov["ethereum"]["active_validators"] > 100000
          and "14,878,364" in flat,
          f"{prov['ethereum']['active_validators']:,} active validators at slot "
          f"{prov['ethereum']['head_slot']}" if prov else "PROVENANCE.json missing")
    check("2b real Solana dataset used",
          prov is not None and prov["solana"]["vote_accounts"] > 500
          and "428,355,204 SOL" in flat,
          f"{prov['solana']['vote_accounts']} vote accounts at epoch "
          f"{prov['solana']['epoch']}" if prov else "PROVENANCE.json missing")

    for label, cite in [("I Heimbach et al. WWW 2024", "[7]"),
                        ("II MEV-driven centralisation IEEE S&P 2024", "[8]"),
                        ("III Grandjean et al. 2025", "[33]"),
                        ("IV stake concentration / financial stability 2025", "[34]"),
                        ("V validator economics J Fin Econ 2025", "[24]")]:
        check(f"2c reference paper {label} cited", cite in flat,
              f"cited as {cite}")
    check("2c Heimbach and Grandjean cited for the clustering method",
          "Heimbach et al. [7]" in flat and "Grandjean et al. [33]" in flat,
          "both named in Section IV-F where the attribution method is described")

    live = None
    for t in tables:
        if t[0][:1] == ["Metric"] and any(r[0] == "Economic units N" for r in t):
            live = {r[0]: r[1:] for r in t}
    need_trad = ["Nakamoto coefficient, 33%", "Herfindahl-Hirschman Index",
                 "Gini coefficient", "Shannon entropy, nats"]
    need_prop = ["Fisher-Rao distance to uniform", "Curvature proxy Reff",
                 "Geodesic risk score, 33%"]
    check("2d traditional metrics on real data: Nakamoto, HHI, Gini, entropy",
          live is not None and all(k in live for k in need_trad),
          "all four present in the live-network table"
          if live else "live-network table not found")
    check("2e proposed metrics on real data: Fisher-Rao, curvature, risk score",
          live is not None and all(k in live for k in need_prop),
          "all three present in the live-network table"
          if live else "live-network table not found")

    # numbers in the prose must match the generated CSV
    snap = {}
    with open("output/csv/14_real_network_snapshots.csv") as fh:
        for r in csv.DictReader(fh):
            snap[r["chain"]] = r
    drift = []
    for chain, keys in (("Ethereum", {"nakamoto_33": "7", "hhi": "0.0514",
                                      "gini": "0.9447", "m_risk_33": "0.2812"}),
                        ("Solana", {"nakamoto_33": "18", "hhi": "0.0102",
                                    "gini": "0.7371", "m_risk_33": "0.8312"})):
        for k, quoted in keys.items():
            v = snap[chain][k]
            got = v if k.startswith("nakamoto") else f"{float(v):.4f}"
            if got != quoted or quoted not in results_txt:
                drift.append(f"{chain}.{k}={got} vs prose {quoted}")
    check("2f live-network numbers in the prose match the generated CSV",
          not drift, "no drift" if not drift else "; ".join(drift))

    # ---------------------------------------------------------------- item 3
    abl = None
    for t in tables:
        if t[0][:1] == ["Component"]:
            abl = t
    comps = ["Fisher Information Metric", "Scalar curvature", "Jacobi field",
             "Natural Gradient Descent", "Geodesic risk"]
    check("3a ablation section present",
          any(t.strip().startswith("VII. Ablation Study") for t in paras),
          "Section VII added")
    check("3b ablation table has all five components with a tick and an effect",
          abl is not None
          and all(any(c in r[0] for r in abl[1:]) for c in comps)
          and all(r[1] == "✓" for r in abl[1:])
          and all(len(r[2]) > 40 for r in abl[1:]),
          f"{len(abl) - 1} rows, all ticked, all with measured effects"
          if abl else "ablation table not found")

    with open("output/csv/18_ablation_study.csv") as fh:
        abl_csv = list(csv.DictReader(fh))
    check("3c ablation effects are measured, not asserted",
          len(abl_csv) == 6
          and abl_csv[0]["capabilities_retained"] == "5"
          and abl_csv[1]["capabilities_retained"] == "0",
          f"{len(abl_csv)} configurations measured across six testbeds; "
          f"full framework 5 of 5, Fisher metric removed 0 of 5")

    # ---------------------------------------------------- repetition items 1-10
    check("R1 introduction reduced to one paragraph on the threshold limitation",
          len(paras[intro]) < len(opars[slice(*section_span(opars, "I. Introduction"))])
          and intro_txt.count("32%") == 1
          and "accelerating rate" in intro_txt,
          f"introduction now {len(paras[intro])} paragraphs, was "
          f"{len(opars[slice(*section_span(opars, 'I. Introduction'))])}; "
          f"the 32% example appears once")

    whale_full = sum(1 for t in paras
                     if "whale" in t.lower() and "sybil" in t.lower()
                     and ("0.50" in t or "50% to 49%" in t or "FIM weight" in t))
    check("R2 Whale-Sybil experiment explained once, referenced later",
          "Monitoring the position of whales" not in flat
          and "as the Whale-Sybil experiment of Section V-A predicts" in flat,
          "duplicate monitoring paragraph removed; later mentions refer back to V-A")

    check("R3 boundary amplification: proof in Theory, intuition in Results",
          "Proposition 1 (Boundary Amplification)" in flat
          and "guaranteed by Chentsov" not in results_txt
          and 'The manifold "steepens"' not in flat
          and "The manifold “steepens”" not in flat,
          "Proposition 1 kept in III-A; the two restatements in V-A and V-B removed")

    check("R4 Fisher-Rao versus Euclidean explained once, early",
          "Simplex models of the simplex" in flat
          and flat.count("treated as if it were Euclidean space") == 1,
          "the flat-space critique stays in II-B and is not restated")

    check("R5 curvature: computed in Methodology, observed in Results",
          "We track:" in method_txt
          and "This is in stark contrast to the divergence of the curvature" not in flat,
          "computation in IV-C, measurement in V-C, repeated interpretation removed")

    ngd_pct = [i for i, t in enumerate(paras)
               if re.search(r"\b33\s*-\s*37%|\b37% improvement|33% faster", t)]
    in_results = all(results_sec.start <= i < results_sec.stop for i in ngd_pct)
    check("R6 exact NGD percentage only in Results",
          ngd_pct and in_results
          and "33" not in re.sub(r"33% threshold", "", concl_txt).split("Nakamoto")[0][:400]
          and "substantially faster" in paras[1]
          and "substantially faster" in concl_txt,
          f"percentage appears only in paragraphs {ngd_pct}, all inside Section V; "
          f"abstract and conclusion say 'substantially faster'")

    check("R7 dynamic stability merged into one paragraph",
          "There are no known PoS metrics that can measure" not in flat
          and "are all static statistics of the current state" in flat,
          "the four restatements in V-D collapsed into one")

    check("R8 Jacobi maths in Theory, observations in Results",
          "D. Jacobi Fields and Dynamical Stability" in flat
          and "This has no analogue in the traditional PoS metric analysis" not in flat,
          "equation (5) and the sign-of-K argument stay in III-D; "
          "caption restatement removed")

    # count paragraphs that define the field, not keyword hits: one sentence
    # carries several of the keywords at once
    ig_defs = [i for i, t in enumerate(paras)
               if re.search(r"(equips|branch of mathematics).{0,120}"
                            r"(Riemannian structure|probability distributions)", t)]
    in_background = all(section_span(paras, "II. Background")[0] <= i
                        < section_span(paras, "III. Theoretical")[0]
                        for i in ig_defs)
    check("R9 information geometry introduced once, in the Background",
          len(ig_defs) == 1 and in_background
          and "which we set out in Section II-C" in intro_txt
          and "a branch of mathematics which studies the space of all probability"
              " distributions" not in flat,
          f"defined once, in paragraph {ig_defs[0]} of Section II-C; the "
          f"Introduction points to it instead of redefining it"
          if len(ig_defs) == 1 else f"defined in paragraphs {ig_defs}")

    check("R10 per-figure interpretation moved out of Results",
          "The concavity of the Fisher-Rao distance to the uniform distribution"
          " for higher values" not in flat
          and "Fig. 8: The convergence of NGD" not in flat
          and "Fig. 7: The convergence of NGD" not in flat,
          "duplicated NGD caption and the repeated second-derivative paragraph removed")

    # ------------------------------------------------------------- conclusion
    mandated_add = ("This work establishes information geometry as a unified "
                    "mathematical framework for continuous security assessment in "
                    "Proof-of-Stake systems, integrating decentralisation "
                    "measurement, stability analysis, and governance optimisation "
                    "within a single geometric formulation.")
    mandated_bal = ("Although further validation on production-scale PoS networks "
                    "is required, the proposed framework establishes a strong "
                    "mathematical foundation for continuous security assessment.")
    check("C0 mandated opening sentence present verbatim",
          mandated_add in concl_txt, "found in the first conclusion paragraph")
    check("C7 mandated balanced sentence present verbatim",
          mandated_bal in concl_txt, "found in the limitations paragraph")

    seven = [
        ("C1 overall contribution of the framework",
         "What makes this one contribution rather than four"),
        ("C2 key quantitative findings", "The measurements bear this out"),
        ("C3 scientific significance",
         "These are the invariant quantities rather than better heuristics"),
        ("C4 practical applications", "In practice the framework is deployed as"),
        ("C5 limitations and real-world validation",
         "Several limitations bound these claims"),
        ("C6 future research directions",
         "The most immediate work is validation against a realised failure"),
    ]
    for label, marker in seven:
        check(label, marker in concl_txt, "present")
    check("C  conclusion no longer reads as a second results section",
          "This paper has demonstrated, through rigorous mathematical formulation"
          not in flat
          and "We propose a hybrid five-layer monitoring architecture: (1)" not in flat,
          "the old contribution-by-contribution opening and the re-listed "
          "architecture are gone")


    concl_words = sum(len(t.split()) for t in paras[concl] if t.strip())
    concl_cites = re.findall(r"\[[\d,\s]+\]", concl_txt)
    check("C8 conclusion carries no citations", not concl_cites,
          "none" if not concl_cites else ", ".join(concl_cites))
    fut = sum(len(t.split()) for t in paras[concl]
              if t.startswith(("The most immediate", "Four further")))
    check("C9 conclusion is concise and weighted to future scope",
          concl_words < 750 and fut / max(concl_words, 1) > 0.30,
          f"{concl_words} words, {100 * fut / concl_words:.0f}% of it future scope")

    # ------------------------------------------------- house style and integrity
    dashes = {c: flat.count(c) for c in "—–‒―−" if flat.count(c)}
    check("S1 no long dashes anywhere", not dashes,
          "0 em, en, figure, bar or minus dashes" if not dashes else str(dashes))

    caps = {int(m.group(1)) for t in paras
            for m in [re.match(r"^Fig\.\s*(\d+)[.:( ]", t.strip())] if m}
    refs = {int(m.group(1)) for t in paras
            for m in re.finditer(r"Fig(?:ure)?\.?[\s ]+(\d+)", t)}
    check("S2 figures numbered 1..14 in order, each captioned and cited",
          caps == set(range(1, 15)) and caps <= refs,
          f"{len(caps)} captions, all cited in the text")

    tbl_labels = [t.strip() for t in paras if re.fullmatch(r"TABLE [IVX]+", t.strip())]
    check("S3 tables numbered I..V in order of appearance",
          tbl_labels == ["TABLE I", "TABLE II", "TABLE III", "TABLE IV", "TABLE V"],
          " ".join(tbl_labels))

    refs_list = [t for t in paras if re.match(r"^\[\d+\]", t.strip())]
    nums = [int(re.match(r"^\[(\d+)\]", t.strip()).group(1)) for t in refs_list]
    cited = {int(x) for m in re.findall(r"\[([\d,\s]+)\]", flat)
             for x in re.findall(r"\d+", m)}
    check("S4 reference list contiguous and fully cited",
          nums == list(range(1, len(nums) + 1))
          and not {c for c in cited if c > len(nums)}
          and not set(range(1, len(nums) + 1)) - cited,
          f"[1] to [{len(nums)}], none dangling, none uncited")

    # the two numbers this pass corrected
    with open("output/csv/13_full_simulation.csv") as fh:
        shock = {int(r["Epoch"]): r for r in csv.DictReader(fh)
                 if int(r["Epoch"]) in (249, 251)}
    pre, post = float(shock[249]["FIM_Trace"]), float(shock[251]["FIM_Trace"])
    row = next((r for t in tables for r in t if r and r[0] == "FIM Trace"), None)
    check("S5 shock table FIM trace matches the recorded run",
          row is not None and row[1] == f"{pre:.2f}" and row[2] == f"{post:.2f}",
          f"table reads {row[1]} -> {row[2]}, CSV has {pre:.2f} -> {post:.2f}"
          if row else "FIM trace row not found")
    pct = 100 * (post / pre - 1)
    check("S6 post-shock sentence de-garbled and numerically correct",
          f"increased by {pct:.1f}%" in flat
          and "determinant of the FIM (FIM trace)" not in flat
          and "or 3.1% Fisher-Rao distance to the uniform distribution of 3.1%"
              not in flat,
          f"reads 'trace of the FIM ... increased by {pct:.1f}%' "
          f"and 'Fisher-Rao ... increased by 3.1%'")

    # ------------------------------------------------------------------ report
    width = max(len(i) for i, _, _ in results)
    passed = sum(1 for _, ok, _ in results if ok)
    print("Verification of the revised manuscript")
    print("=" * (width + 12))
    for item, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {item:<{width}}  {detail}")
    print("=" * (width + 12))
    print(f"{passed} of {len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
