# Development evaluation results

Dataset `golden-v1`, corpus `regulatory-dev-corpus-v1`. These results use the fixture passages and the development split.

| Run | Dev questions | Answerable | Source Recall@5 | Source MRR@5 |
|---|---:|---:|---:|---:|
| Keyword-only baseline | 50 | 36 | 0.00 | 0.00 |
| Dense | 50 | 36 | 0.9861 | 0.9306 |
| Dense + keyword (RRF) | 50 | 36 | 0.9861 | 0.9306 |
| Dense smoke check | 5 | 5 | 1.00 | 1.00 |
| Dense + keyword smoke check | 5 | 5 | 1.00 | 1.00 |

On all 50 dev questions, dense and hybrid tied on both metrics. The paired runs share an embedding per question and a database fixture. PostgreSQL database `eval_compare_dev_1798147498781`, dense run `43388923-b671-45ba-b974-922931019837`, hybrid run `1255210d-fe79-4eed-a0bc-87327b2c4313`. The five-question smoke results describe a smaller sample.

The retrieval measurements estimate source overlap on seven fixture documents. Live reranking and comparisons of faithfulness, context precision and abstention are pending. The synthetic generation probe timed out on 25 Dec 2026. Judge scores can vary with the judge, prompt and available evidence. Compare trends on matched questions and report coverage alongside metric means. Held-out scoring is reserved for final evaluation.
