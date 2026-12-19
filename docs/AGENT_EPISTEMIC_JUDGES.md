# Single-agent brief | Epistemic uncertainty in LLM judges

Use alongside the root AGENTS.md on judge-uq-2027. Complete its Phases 1–2 once. Fold the work below into its existing deliverables. Check local uncommitted work before editing. No model calls or policy fitting in these phases.

## Central question

When two judgments have the same confidence and ensemble disagreement, does knowing *what varied* tell us which judgment can be improved and how?

An evaluator can consistently misapply a rule. Another may understand the rule yet favor the first response. The same aggregate uncertainty can accompany different errors. A useful signal should predict the benefit of a specific remedy on unseen questions, including the risk of reversing a correct verdict.

## Phase 1 | Build the argument in docs/THEORY.md

Answer these questions in order. For each, give assumptions, an observable test, and a result that would weaken the proposed interpretation.

1. **What is unknown, and to whom?** Separate uncertainty about an objectively correct winner, uncertainty about a population's vote distribution, and variability across judging procedures. Define the target, information available and source of randomness for every estimator. Explain why repeated judge calls alone cannot identify human disagreement or distinguish shared bias from reliable consensus.
2. **What does pooling hide?** Let p[t,o] be the probability of canonical A after undoing presentation order, indexed by prompt wording t and order o. Compare two analytical matrices with rows [0.9,0.3], [0.9,0.3] versus their transpose. Verify the same mean, predictive entropy, mean member entropy and between-member MI proxy. Show that the first varies only by order and the second only by wording. Prove which distinctions any permutation-invariant summary loses. Label this a mathematical illustration. It establishes loss of source information. A claim about utility additionally requires different conditional action gains.
3. **When does lost information matter?** For actions a,b let D(X)=Q(X,a)-Q(X,b) be their conditional net utility difference and Z a pooled statistic. Derive the two-action value gap as (E|D| - E|E[D|Z]|)/2 using max(u,v)=(u+v+|u-v|)/2. Characterize equality including ties. Show why a change in the size of a gain can leave decisions unchanged, whereas both signs within a stratum can make pooling costly. Explain limitations of transferring this result to more actions. Distinguish fitted-policy comparisons from population values.
4. **What can an intervention resolve?** Separate predicting baseline error from predicting the relative benefit of two actions. Derive net accuracy gain as the probability of a correction minus the probability of a regression. Give a counterexample where confidence increases while accuracy falls. State what extra assumptions would justify interpreting a gain as evidence of missing knowledge. A larger model also changes behavior, and a rubric edit may change the target.
5. **What would be new?** Audit the sources below and the root reading list. Compare target, information available before action, intervention, comparator and held-out endpoint. Mark standard identities as background. Treat the value of retaining perturbation identity at matched cost as a hypothesis pending a novelty check.

## Phase 2 | Make the questions testable

- Follow the root data preparation and split requirements. Keep JudgeBench objective labels separate from ChaosNLI human votes. Use the latter to check annotation-count effects only. Never infer human preferences from repeated model calls.
- Define a future record schema with question group, pair ID, canonical candidate IDs, prompt ID, presentation order, model revision, draw ID, action, probabilities and incremental cost. Keep references and action outcomes inaccessible to the selector. Preserve the four baseline cells before aggregation.
- Specify three feature sets from identical baseline calls. First use mean probability and task/length controls. Then add pooled disagreement. Finally add absolute differences of row means, column means and the absolute difference of within-row order contrasts. Include a table of expected values for the two analytical matrices. Treat wording/order effects as procedural sensitivity. In binary judging entropy and maximum probability give the same confidence ordering.
- Predefine a future paired comparison of target-preserving rubric clarification versus a larger judge, plus accept and a fresh paraphrase control. Use both orders for each and match prompt counts across active actions. Charge for all baseline probes and incremental calls. Define the aggregation and tie rule before viewing outcomes. Do not count order averaging twice as an intervention if already used at baseline.
- Primary future test: compare held-out net utility of selectors with pooled versus source-specific features at the same budget and model capacity. Fit on train, select on dev, evaluate once on test. Include best fixed action chosen on dev, random routing, confidence-only, and a feature permutation control within comparable confidence/task groups. Bootstrap paired differences by question group. Report corrections and regressions separately, including low-disagreement failures. Check overlap and sample size before interpreting strata.
- If richer features predict error but do not improve routing, report that distinction. If all actions agree or one dominates, quantify the limited opportunity for routing. Wide intervals leave the question open. Do not infer irreducible uncertainty from unsuccessful interventions.

## Return

Add a one-page summary to docs/PHASE_1_2_HANDOFF.md with the strongest defensible claim, closest prior work, one worked proof, data readiness, unresolved assumptions and one decisive Phase 3 comparison. Mark future experiments as planned. Stop after the root Phase 2 checks.

## Starting references

- [Bengs et al., second-order scoring rules](https://proceedings.mlr.press/v202/bengs23a.html)
- [Hofman et al., proper scoring rules for uncertainty](https://arxiv.org/abs/2404.12215)
- [Hofman et al., task-dependent uncertainty measures](https://arxiv.org/abs/2512.12341)
- [Lail, judge uncertainty and expert labels](https://arxiv.org/abs/2609.06444)
- [SCOPE, order-averaged preference entropy](https://proceedings.mlr.press/v306/badshah26a.html)
