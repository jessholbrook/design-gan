# Storefront exams

The labeled benchmark only holds shops the tester was fixed for, so a perfect
score there says nothing about the next shop. A blind exam does. Each one was
run once, in this order:

1. Commit the tester. That commit is frozen for the exam.
2. Writers who know nothing about the tester make 15 new shops: 10 that work and
   5 with one realistic bug that keeps every product out of the cart.
3. The files are shuffled. Separate shoppers, not told how many are broken, try to
   buy from each on desktop and phone. Their labels are committed.
4. The frozen tester runs once on all 15.

| Exam | Tester commit | Correct | Wrong passes | Wrong fails | Root causes |
|---|---|---|---|---|---|
| 1 | `f1446a0` | 6/15 | 0 | 9 | Knew one way to buy; matched exact button wording; pages could not use browser storage |
| 2 | `1225c3a` | 15/15 | 0 | 0 | None |

`labels.json` holds the shoppers' verdicts and evidence, `results.json` the
tester's. No label was changed and no exam was scored twice. A used exam is
practice material: `tests/test_storefront_exams.py` replays it.

Limits: writers, shoppers, and tester author were all AI models and may share blind
spots. All five broken shops in exam 1 had the same kind of bug, so exam 2 gave
each writer a different area for theirs. With 10 working shops, a perfect score
is still consistent with misjudging about one working shop in four.
