# AI use in this project

Proposed. Takes effect once both authors approve this PR.
Sources were checked 2026-11-23 (links at the bottom).

## Rules

1. **Humans own the science.** Humans write the research question, the trait loss, the metrics, the projection rule and the analysis plan. AI may then implement code to that spec. AI-suggested research ideas are disclosed, because ACL requires it.
2. **Humans own every claim.** Authors answer for every line of code, number and citation, whoever wrote it. AI is never an author, at any venue.
3. **Label AI-assisted work.**
   - Commits made with an assistant carry a `Co-Authored-By:` trailer.
   - AI-assisted PRs get an `ai-assisted` label and stay small.
   - Nothing is pushed, opened or commented on in this repo without a human author's OK.
4. **Verify before it counts.**
   - Core maths we implement ourselves (projections, losses, metrics) gets tests against small cases worked out by hand. Functions from well-validated libraries (e.g. PyTorch, NumPy) don't need their own hand checks, but our use of them does: tests cover the inputs we pass, signs, masking and averaging.
   - Any number a headline claim rests on is reproduced by a second, independent implementation, as with the MNIST checks.
   - An AI's report of its own result is not evidence. Rerun the check yourself.
5. **Make results reproducible.**
   - Every reported number traces to a commit, a config and a seed.
   - One script regenerates every table and figure.
   - Log compute, hyperparameters, package versions and the number of runs as you go (ARR checklist C1–C4).
6. **Look up citations; never take them from memory.**
   - Check every reference against its record: the title, not just that the DOI resolves.
   - ARR can desk-reject for "hallucitations", and ICLR and NeurIPS treat fabricated references as misconduct.
7. **Paper text is human-written.**
   - AI may only polish language the authors wrote. Grammar and spell checkers need no disclosure.
   - Any AI-generated text is disclosed, together with where it was used and that it was checked.
8. **Reviewing.** Never paste or upload a paper we are reviewing, or its code, into an LLM. ACL, NeurIPS, ICML and ICLR all prohibit this.

## Minimum disclosure by venue

| Venue | Where | Covers code? |
|---|---|---|
| ARR / ACL 2027 | Checklist E1 + Acknowledgements (code details may go in the README) | Yes |
| ICLR 2026 | Paper + submission form | Yes (writing, ideas, code, analysis) |
| ICML 2027 | AI Disclosure Statement at the end of the paper, outside the page limit | Yes, if substantial |
| NeurIPS 2025/26 | Methods, only if the LLM is a core or non-standard part of the method | No |

Workshops usually follow their parent conference's policy. Check each call for papers.

## Draft Acknowledgements text

> We used Claude (Anthropic) as a coding assistant to implement experiment and analysis code, following specifications written by the authors. All AI-assisted code was reviewed by the authors and validated by unit tests and, for headline results, an independent re-implementation. No AI tool was used to generate research ideas or paper text beyond language polishing. [Edit to match actual use.]

## Sources (fetched 2026-11-23)

- ARR call for papers, "AI Writing/Coding Assistance Policy" and desk-rejection list: https://aclrollingreview.org/cfp
- ARR Responsible NLP checklist (E1, C1–C4): https://aclrollingreview.org/responsibleNLPresearch/
- ACL Policy on Publication Ethics §4.2.2: https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics. This page blocks automated fetching, so read it yourself before quoting it.
- ICLR 2026 LLM policy: https://blog.iclr.cc/2025/08/26/policies-on-large-language-model-usage-at-iclr-2026/
- ICML 2027 generative-AI policy for authors: https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors
- NeurIPS LLM policy: https://neurips.cc/Conferences/2025/LLM and checklist: https://neurips.cc/public/guides/PaperChecklist
- METR developer-productivity RCT (arXiv 2507.09089) and its Feb 2026 update: https://metr.org/blog/2026-02-24-uplift-update/
