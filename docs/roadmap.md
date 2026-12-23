# Product optimization roadmap

The v2 north star is an autonomous loop that improves a bounded product artifact
against a frozen, product-specific scenario suite. One behavioral metric ranks
candidates; correctness and accessibility remain hard promotion gates.

## Implemented foundation

- A single-page HTML artifact evolves through a greedy candidate loop.
- Browser task completion is the design run's primary score.
- SUS remains diagnostic feedback.
- Accessibility and runtime correctness block promotion.
- Every candidate and its rendered artifacts remain available in SQLite and the
  run viewer/scrubber.

## Implemented milestone sequence

1. **Stable run contracts — complete**
   - Freeze a versioned evaluation plan on the run.
   - Freeze a versioned artifact policy on the run.
   - Record an explicit promotion decision for every candidate.
2. **Bounded artifacts — complete**
   - Enforce standalone, offline HTML and a maximum artifact size.
   - Treat boundary violations as promotion-blocking correctness failures.
3. **Repeated evaluation and significance — complete**
   - Replay every scenario for a fixed number of trials.
   - Promote improvements only when paired binary outcomes clear a one-sided
     exact sign test and the configured minimum effect.
4. **Candidate lineage — complete**
   - Persist the parent iteration used to generate each candidate.
   - Persist promotion status, reason, effect size, comparable trials, and
     p-value.
5. **Multiple product domains — complete**
   - Keep a landing-page primary-action profile.
   - Add a lead-generation form-completion profile.
   - Select a profile before the run; never change it mid-run.
6. **Operator controls and observability — complete**
   - Expose domain, trial count, and significance threshold in CLI/API/viewer.
   - Show frozen plans, artifact boundaries, lineage, and promotion evidence in
     the existing run viewer and scrubber.

## Deliberate boundaries

- Browser actions remain deterministic and semantic in this roadmap. A
  model-driven browser actor can be added as another evaluator version after a
  recorded benchmark demonstrates better validity.
- Significance uses paired task/trial outcomes, not noisy subjective scores.
- Conversation runs retain their current CUS path until they have their own
  domain-specific frozen scenario suite.
- The system does not mutate arbitrary repositories. The mutable artifact stays
  one standalone HTML document; widening that boundary requires a new artifact
  policy version.

## Completion criteria

- Existing databases migrate in place and legacy runs remain viewable.
- Existing viewer and scrubber routes remain intact.
- Every design run can explain: what was frozen, what was attempted, why a
  candidate was blocked or rejected, and why a candidate was promoted.
- The full automated suite and real Chromium smoke scenarios pass.

All criteria above are met by `codex/product-optimization-roadmap`.

## Evaluator-rigor follow-on — complete

1. **Recorded validity benchmark**
   - Added a labeled Chromium corpus covering expected passes and failures,
     distractor forms, mobile visibility, keyboard activation, and cart-state
     false positives.
   - The semantic-v3 actor scores 13/13 on corpus v2. The recorded report is
     `docs/evaluator-benchmark-semantic-v3.json`.
   - A model-driven actor remains outside the north-star path: it cannot show
     better validity on the current corpus, and would add cost and variance.
2. **Controlled scenario variations**
   - Domain profiles now freeze concrete pointer/keyboard and desktop/mobile
     conditions rather than treating identical reruns as distinct scenarios.
   - Trials still repeat each condition to detect runtime instability.
3. **Non-adaptive holdout audit**
   - Two development scenarios drive iteration feedback and promotion.
   - One holdout scenario is omitted from generator feedback and runs exactly
     once against the final promoted artifact.
   - Holdout score, pass/fail, evidence, timestamp, and audited iteration are
     persisted on the run and shown in the viewer and scrubber.
4. **Third concrete domain**
   - Added a single-product storefront profile whose north star is successful
     add-to-cart completion with visible cart evidence.
   - Generic visual change does not count as cart completion.

## Calibration and cross-run follow-on — complete

1. **Expanded evaluator validity corpus**
   - Corpus v3 adds generation-shaped failure classes: cookie controls mistaken
     for primary actions, action runtime errors, form spinners without success,
     explicit form receipt states, and pre-existing cart counts.
   - Semantic-v4 fixes those false positives and records 19/19 labeled cases in
     `docs/evaluator-benchmark-semantic-v4.json`.
   - These cases are regression seeds, not a claim that the corpus represents
     the frequency of failures in production-generated artifacts.
2. **Empirical calibration**
   - Three isolated replays per case produced 57/57 correct outcomes and 0%
     observed flakes. The machine-readable result is
     `docs/evaluator-calibration-semantic-v4.json`.
   - At α=0.05, an all-win exact sign test first clears the threshold with five
     discordant pairs (p=0.03125). The default is now five trials, not six.
   - `design-gan calibrate-evaluator` recomputes mismatch/flake rates and raises
     the recommended odd trial count when majority-error risk exceeds alpha.
3. **Cross-run incumbent ledger**
   - Every design run receives an explicit product optimization key or a stable
     normalized-brief key. Incumbents are separated by that key plus frozen
     domain, evaluator, and artifact-policy versions.
   - Search remains independent. Only after search ends are the final candidate
     and current incumbent freshly replayed on the same untouched holdout.
   - A fully passing challenger replaces the incumbent only when paired holdout
     outcomes clear minimum effect and significance. Ties, failures, and
     inconclusive audits retain the existing incumbent.
   - SQLite preserves incumbent lineage and challenge evidence. The CLI, API,
     run viewer, and scrubber expose the result without removing history.

## Provenance, saturation, and concurrency follow-on — complete

1. **Generated-run case capture**
   - `capture-evaluator-case` extracts a frozen task and exact HTML from a stored
     run iteration, records its run/iteration/task provenance and artifact hash,
     and requires an explicit operator pass/fail label.
   - Benchmark and calibration commands accept a case directory and reject
     invalid, duplicate, or artifact-policy-violating fixtures.
   - `/api/evaluator-cases` exposes case metadata and provenance without leaking
     the captured HTML. Fixtures remain local by default because they contain
     the complete generated artifact.
2. **Expanded sequestered holdouts**
   - Every concrete domain now freezes two development and two holdout scenarios.
   - The second holdout adds a mobile-keyboard condition, reducing the chance
     that a single pointer condition saturates while keeping the suite concrete.
3. **Concurrent challenge arbitration**
   - Ledger writes compare the incumbent evaluated by the challenger with the
     active incumbent inside one immediate SQLite transaction.
   - On conflict, the orchestrator fetches and replays the new incumbent once.
     A second conflict records a non-mutating inconclusive challenge, preserving
     the latest incumbent and bounded evaluator cost.
   - Conflict/retry evidence is persisted and visible through the run API,
     detail page, and existing scrubber.
4. **Recorded corpus-v4 calibration**
   - Corpus v4 adds mobile-keyboard success cases for all three domains.
   - Semantic-v4 records 22/22 correct outcomes in
     `docs/evaluator-benchmark-semantic-v4-corpus-v4.json`.
   - Three isolated replays record 66/66 correct outcomes, 0% observed flakes,
     and a five-trial recommendation in
     `docs/evaluator-calibration-semantic-v4-corpus-v4.json`.

## Uncertainty and composition follow-on — complete

1. **Descriptive confidence intervals**
   - Benchmark and calibration reports now record configurable two-sided Wilson
     intervals, defaulting to 95% confidence.
   - The 22/22 benchmark has a descriptive 85.1–100% interval. The 66/66 replay
     accuracy has a 94.5–100% interval, while 0/22 unstable cases still permits
     a 0–14.9% interval.
   - Reports explicitly state that the curated corpus is not a random sample of
     production artifacts. Repeated outcomes also share case structure, so the
     intervals must not be presented as production prevalence bounds.
2. **Corpus composition**
   - Machine-readable reports enumerate domain, expected outcome, behavior,
     interaction mode, exact viewport, and provenance-source counts.
   - CLI output surfaces the core domain, label, and provenance composition so
     a perfect headline score cannot hide an all-built-in or imbalanced corpus.
3. **Report contract**
   - Benchmark and calibration JSON now use report schema v2 while retaining
     evaluator corpus v4 and semantic actor v4.
   - `--confidence` changes the descriptive interval level without changing the
     frozen evaluator, corpus labels, promotion alpha, or trial recommendation.

## Operator review workflow — complete

1. **Run-history review queue**
   - `/evaluator-review` groups repeated trial outcomes by run, iteration, and
     frozen task, prioritizing evaluator failures while allowing successful
     outcomes to be included for balanced review.
   - Each item links to the existing sandboxed artifact, shows observed trials
     and runtime errors, and marks outcomes already captured in the local
     corpus. The run viewer and scrubber remain unchanged.
2. **Authenticated provenance capture**
   - `POST /api/evaluator-cases` reuses the optional viewer write token and
     requires an explicit operator pass/fail label plus a stable case id.
   - Captured fixtures contain the exact stored artifact, frozen task, artifact
     hash, and run provenance. The read APIs and page never expose artifact HTML.
   - Exclusive fixture creation returns a conflict rather than silently
     replacing an existing label.

## Provenance corpus admission — complete

1. **Auditable labels**
   - New CLI and viewer captures require a stable reviewer id and a 10–2000
     character rationale in addition to the pass/fail judgment.
   - Review metadata round-trips in the local fixture but remains absent from
     the open case-list API. Existing fixtures still load but do not qualify for
     actor admission when the audit trail is missing.
2. **Fail-closed readiness audit**
   - Policy v1 requires 24 qualifying real-run cases, eight per existing domain,
     three labels of each outcome per domain, and three distinct source runs per
     domain. No run may contribute more than four qualifying cases.
   - The audit excludes built-in cases, missing or mismatched provenance,
     mismatched artifact hashes, duplicate run/iteration/task provenance, and
     duplicate artifact/task evidence.
   - `audit-evaluator-corpus`, `/api/evaluator-corpus-readiness`, and the review
     page expose the same machine-readable blockers. A passing audit permits an
     actor comparison but is not a production-representativeness claim.

## Bias-controlled evidence collection — complete

1. **Balanced candidate sampling**
   - The default review queue round-robins across the three product domains and
     evaluator-observed pass/fail strata instead of prioritizing failures.
   - Sampling policy v1 removes evidence with an audited label, deduplicates
     identical artifact/task pairs, and caps each source run at four candidates
     so one optimization trajectory cannot dominate collection.
   - These strata control candidate selection only. They do not substitute the
     evaluator result for the operator's independent pass/fail judgment.
2. **Blinded labeling surface**
   - `/evaluator-review` hides the evaluator verdict, trial counts, and runtime
     errors while the reviewer inspects and labels the stored artifact.
   - `/api/evaluator-review-queue` exposes the same balanced queue without HTML
     or evaluator observations. The prior candidate API and an explicit viewer
     reveal remain available for separate diagnostic use.
   - The run viewer, artifact sandbox, and scrubber remain unchanged.

## Perceivable-response correction — complete

1. **The defect**
   - Semantic-v4 compared `innerText` before and after activation. `innerText`
     includes text hidden by opacity, clipping, or off-screen transforms, so a
     pre-rendered dialog that faded in registered as no response.
   - Live Run 7, iteration 1 was recorded as 0/10 for this reason. Replayed with
     semantic-v5, both of its iterations pass 10/10 development and 10/10 holdout
     trials. The stored run is unchanged.
2. **Semantic-v5**
   - Compares what is perceivable: effective opacity, visibility, clipping, and
     position. Applies to primary actions, form success, and cart evidence, and to
     choosing which control or form to exercise.
   - Counts a newly visible page dialog as a response. A text change must add a
     readable word; punctuation or removed content alone no longer passes.
   - The incumbent ledger is keyed by evaluator version, so semantic-v4 incumbents
     are not challenged by semantic-v5 runs.
3. **Corpus v5**
   - Adds eight cases for these failures. Semantic-v4 scores 23/30 on it and
     semantic-v5 scores 30/30, with 90/90 correct replays. Reports are
     `docs/evaluator-benchmark-semantic-v5-corpus-v5.json` and
     `docs/evaluator-calibration-semantic-v5-corpus-v5.json`.
4. **Known limits**
   - Any newly readable word still counts for a primary action, however
     irrelevant. Content that changes by itself, such as a countdown, can be
     mistaken for a response.
   - Repeated trials replay one fixed page, so they detect flakiness but are not
     independent evidence that a design improved.

## Multi-product storefronts — complete

1. **The defect**
   - Semantic-v5 assumed the add-to-cart control was on the opening page. When it
     was not, the actor activated anything that mentioned a cart, such as the
     button that opens it.
   - Live Run 11, iteration 1 was recorded as 0/10 for this reason. Its shop keeps
     "Add to Cart" inside a product dialog. Replayed with semantic-v6, it passes
     10/10 development and 10/10 holdout trials. The stored run is unchanged.
2. **Semantic-v6**
   - Without an add-to-cart control in view, opens one product and looks again.
     Keyboard tasks only open products that take focus.
   - Opening a cart that already holds an item no longer counts as adding one.
3. **Corpus v6**
   - Adds six storefront cases. Semantic-v5 scores 32/36 on it and semantic-v6
     scores 36/36, with 108/108 correct replays. Reports are
     `docs/evaluator-benchmark-semantic-v6-corpus-v6.json` and
     `docs/evaluator-calibration-semantic-v6-corpus-v6.json`.
4. **Known limits**
   - Superseded by semantic-v7 below.

## Real shops without headings, and required options — complete

1. **The defect**
   - Semantic-v6 recognized a product only by a price next to a heading or image,
     never chose an option, and read "Click to view and add to cart" as an
     add-to-cart control.
   - Live Run 14, iteration 1 and Run 13, iterations 1 and 2 were recorded as 0/10
     for these reasons. Replayed with semantic-v7, Run 14, iteration 1 and Run 13,
     iteration 1 pass every task. Run 13, iteration 2 still fails, now for a real
     defect: adding an item throws a script error. The stored runs are unchanged.
     All three were also blocked by accessibility, so no selection would change.
2. **Semantic-v7**
   - Recognizes a card-sized control with a price and a name as a product.
   - When the cart control is disabled, or does nothing, picks the first choice in
     each unanswered option group beside it and tries again.
   - Skips a sold-out product when another is for sale.
3. **Corpus v7**
   - Adds ten storefront cases, three of which must fail. Semantic-v6 scores 39/46
     on it and semantic-v7 scores 46/46, with 138/138 correct replays. Reports are
     `docs/evaluator-benchmark-semantic-v7-corpus-v7.json` and
     `docs/evaluator-calibration-semantic-v7-corpus-v7.json`.
4. **Known limits**
   - Superseded by semantic-v8 below.

## Finding products by trying — complete

1. **The defect**
   - Semantic-v7 still guessed which control opens a product from its wording and
     layout. In live Run 15, iteration 1 it skipped a "View →" button and a card
     with a button inside, and reported that no product could be opened.
   - The zero was right for another reason: the product opens, but adding it throws
     a script error. The generator was told to fix the wrong thing.
2. **Semantic-v8**
   - Tries up to six kinds of control, likeliest first, and keeps the first that
     reveals an add-to-cart control. The page is reloaded between tries.
   - Wording and layout now only decide the order. Script errors raised while
     trying still fail the task.
3. **Corpus v8**
   - Adds nine storefront cases, four of which must fail. Semantic-v7 scores 50/55
     on it and semantic-v8 scores 55/55, with 165/165 correct replays. Reports are
     `docs/evaluator-benchmark-semantic-v8-corpus-v8.json` and
     `docs/evaluator-calibration-semantic-v8-corpus-v8.json`.
4. **Known limits**
   - Superseded by semantic-v9 below.

## Following "Add to Cart" into the product — complete

1. **The defect**
   - On many shops "Add to Cart" on a product card opens the product, so an option
     can be picked first. In live Run 17, semantic-v8 scored two working shops 0/10:
     it clicked such a button and stopped (iteration 3), or read "View … and add to
     cart" as neither an add button nor a way in (iteration 2).
   - Iteration 3 had no blocking defects, so it also became the run's first winner
     with 0% of tasks completed.
2. **Semantic-v9**
   - When a click changes no cart but reveals a new add-to-cart control, it chooses
     options and uses that one. A shop that only redraws its list does not count.
   - After choosing options it stays with the same control, not one behind it.
3. **First winner**
   - A version must complete at least one task to be the first winner
     (`no_task_completed` otherwise).
4. **Corpus v9**
   - Adds eight storefront cases, four of which must fail. Semantic-v8 scores 59/63
     on it and semantic-v9 scores 63/63, with 189/189 correct replays. Reports are
     `docs/evaluator-benchmark-semantic-v9-corpus-v9.json` and
     `docs/evaluator-calibration-semantic-v9-corpus-v9.json`.
5. **Known limits**
   - Superseded in part by semantic-v10 below.
   - It takes one route to the cart. Run 17, iteration 4 also logs a script error
     when adding from the product view, which the tester's quick-add route misses.
   - It buys the first product that opens, and tries only the first choice in each
     option group, so a shop whose first combination is sold out can still fail.
   - Every storefront failure so far was found by shopping the page by hand. Treat
     a zero as unconfirmed until someone has.

## Blind exams and exploring — complete

1. **The problem**
   - Every storefront fix added the shop that exposed it to the corpus, so the
     benchmark stayed at 100% while new shops kept fooling the tester. In live
     Run 18 it scored two working shops 0/5 on desktop because "Add to Cart" was
     below the fold inside the product window.
2. **Blind exams**
   - The tester is frozen, then judged once on 15 new shops that others wrote and
     labeled. The steps, shops, labels, and results are in `tests/exams/`.
   - With only the scrolling fix it scored 6/15: it failed 9 of 10 working shops.
3. **Semantic-v10**
   - Reaches anything a panel can scroll to, but not content that is cut off.
   - Tries the direct route first. If that fails, it explores: it tries the likeliest
     control, watches what changes, and stops when the order holds something. This
     covers quantity steppers, sliders, order sheets, bundles, and quizzes.
   - Checks an apparent add against the shop's own cart, so an "Added!" message or
     a count alone cannot pass.
   - Loads pages from a real address, so shops can use browser storage.
   - Scored 15/15 on a second exam with new shops.
4. **Corpus v10**
   - Adds four scrolling cases, two of which must fail: 67/67. Reports are
     `docs/evaluator-benchmark-semantic-v10-corpus-v10.json` and
     `docs/evaluator-calibration-semantic-v10-corpus-v10.json`.
5. **Known limits**
   - It needs the shop to show its order in words: a count, a total, or a message.
   - It buys by one route, so an error on another route goes unseen.
   - It explores for at most 28 seconds. The slowest working exam shop, a build-a-box
     sweet shop, took 24, so a slow server could still fail one like it.
   - 10 working shops is a small sample. Set a new exam before relying on it more.

## Next research decisions

- Use the balanced, blinded review queue during actual design runs to
  accumulate pass and failure examples; the repository intentionally does not
  fabricate or check in a private run fixture merely to claim real-run
  coverage.
- Reconsider a model actor only if it beats semantic-v10 on the expanded,
  provenance-backed corpus within explicit cost, latency, and repeatability
  budgets.
- Decide whether final actor adoption requires a second blinded reviewer and an
  adjudication record; policy v1 records one accountable operator judgment.
- Add another product domain only when it has a specific mutable artifact,
  frozen task contract, labeled failure cases, and a defensible north star.
