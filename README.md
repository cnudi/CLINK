# CLINK

Conformal retrieval of complete reasoning chains for knowledge-graph RAG.

A knowledge-graph retriever returns a ranked list of triples. CLINK decides where to cut that list so
that the kept triples hold a complete reasoning chain with a chosen probability. It works on the scores
of any retriever and needs a few hundred labeled questions. CLINK trains no model. CLINK-L learns where
chains complete and gives shorter contexts with the same guarantee.

This is the code for our WSDM 2027 paper, *CLINK: Conformal Retrieval of Complete Reasoning Chains for
Knowledge-Graph RAG*, by Soyoung Park and Sungsu Lim. It also contains later extensions such as CLINK-L.

## Quick start

```bash
git clone https://github.com/cnudi/CLINK.git
cd CLINK
pip install numpy
python example.py
```

`example.py` calibrates CLINK on made-up lists and checks the coverage on new ones in a few seconds.

## Use it on your own retriever

**1. Prepare labeled questions.** For each one you need the ranked list and its gold triples.

```python
import clink

triples = [("Eiffel Tower", "located in", "Paris"),          # sorted by score, best first
           ("Eiffel Tower", "country", "France"),
           ("France", "capital", "Paris"),
           ("France", "currency", "Euro")]
scores = [0.9, 0.8, 0.5, 0.3]
gold = [("Eiffel Tower", "country", "France"), ("France", "currency", "Euro")]

k_star = clink.needed_prefix(triples, gold, topics=["Eiffel Tower"], answers=["Euro"])
print(k_star)                                                # 4: the chain is complete after four triples
```

**2. Calibrate.** Split the labeled questions into a small learn set and a calibration set. Each set is a
pair of lists: the scores and the `k_star` of every question.

```python
rule = clink.fit(learn=(learn_scores, learn_k_stars), cal=(cal_scores, cal_k_stars), alpha=0.1)
```

**3. Cut the list of a new question.** With `alpha=0.1`, the context holds a complete chain with
probability at least 90%, provided that the full list holds one.

```python
context = triples[:clink.retrieve(scores, rule)]
```

## Variants

- **CLINK-hop** meets the target for every hop count: `clink.fit_per_depth`.
- **CLINK-L** learns the cut. It also reads the triples and needs scikit-learn.

  ```python
  question = dict(triples=triples, scores=scores, topics=topics, question="Which currency ...?")
  learned = clink.LearnedCut(alpha=0.1).fit(learn=(learn_questions, learn_k_stars), cal=(cal_questions, cal_k_stars))
  context = triples[:learned.retrieve(question)]
  ```

- **Demotion** moves triples that are not yet connected to a topic entity down the list:
  `clink.demote(triples, scores, topics)`. It never lengthens the needed prefix and works with either method.

## Reproduce the tables

```bash
pip install -r requirements.txt
python scripts/coverage_table.py --data webqsp   # coverage and size, WebQSP (or cwq)
python scripts/learned_table.py --data webqsp    # CLINK against CLINK-L (--demote for demoted lists)
python scripts/llm_table.py                      # LLM accuracy and prompt tokens
python -m pytest tests                           # needs pytest
```

`coverage_table.py` downloads the public SubgraphRAG candidate lists from Hugging Face and runs on a CPU.
The splits are drawn from fixed seeds, so no split files are needed.

`llm_table.py` reads `results/llm_per_question.csv.gz`, which holds one row per question, split, method,
and LLM: context size, whether the context holds a chain, prompt tokens, Hit, Hit@1, and F1. No API key is
needed.

## Files

| Path | Content |
|---|---|
| `clink/core.py` | needed prefix, score-rank blend, calibration, CLINK, CLINK-hop |
| `clink/learned.py` | CLINK-L and demotion |
| `clink/baselines.py` | Top-K, Adaptive-k, Answer-CP, Triple-CP |
| `clink/data.py` | loader for the SubgraphRAG candidate lists |
| `scripts/` | the tables above |
| `results/` | per-question LLM results |
| `tests/` | checks of the needed prefix, the weakest-link lemma, and coverage |

## Citation

```bibtex
@inproceedings{park2027clink,
  title     = {{CLINK}: Conformal Retrieval of Complete Reasoning Chains for Knowledge-Graph {RAG}},
  author    = {Park, Soyoung and Lim, Sungsu},
  booktitle = {Proceedings of the 20th ACM International Conference on Web Search and Data Mining},
  series    = {WSDM '27},
  year      = {2027}
}
```

## License

MIT
