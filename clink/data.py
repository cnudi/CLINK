"""Load the public SubgraphRAG candidate lists and turn them into CLINK inputs."""
import pickle

import numpy as np

from .core import needed_prefix
from .learned import demote

REPO = "siqim311/SubgraphRAG"
FILES = {"webqsp": "scored_triples/webqsp_240912_unidir_test.pth",
         "cwq": "scored_triples/cwq_240907_unidir_test.pth"}


def load_raw(name_or_path):
    """`webqsp` or `cwq` (downloaded from Hugging Face), or a path to a .pth or .pkl file."""
    path = str(name_or_path)
    if path in FILES:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=REPO, filename=FILES[path])
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


class Questions:
    """Labeled questions whose candidate list holds a gold chain."""

    def __init__(self, raw, demoted=False):
        self.ids, self.scores, self.k_star, self.depth = [], [], [], []
        self.answer_score, self.gold_scores, self.items = [], [], []
        for qid, rec in raw.items():
            score = {}
            for h, r, t, s in rec.get("scored_triples") or []:
                key = (str(h), str(r), str(t))
                score[key] = max(float(s), score.get(key, -np.inf))
            triples = sorted(score, key=lambda x: -score[x])          # stable: ties keep the list order
            topics = [str(e) for e in rec.get("q_entity_in_graph") or []]
            answers = {str(e) for e in rec.get("a_entity_in_graph") or []}
            gold = list(dict.fromkeys(tuple(map(str, t[:3])) for t in rec.get("target_relevant_triples") or []))
            depth = rec.get("max_path_length")
            if not (triples and gold and topics and answers) or depth is None:
                continue
            if demoted:
                triples, new = demote(triples, [score[t] for t in triples], topics)
                score = dict(zip(triples, new))
            k = needed_prefix(triples, gold, topics, answers)
            if not np.isfinite(k):
                continue
            self.ids.append(qid)
            self.scores.append(np.array([score[t] for t in triples]))
            self.items.append({"triples": triples, "scores": self.scores[-1], "topics": topics,
                               "question": str(rec.get("question", ""))})
            self.k_star.append(k)
            self.depth.append(min(int(depth), 3) if int(depth) > 1 else 1)
            self.answer_score.append(next((score[t] for t in triples if t[0] in answers or t[2] in answers), -np.inf))
            self.gold_scores.append(np.array([score.get(t, -np.inf) for t in gold]))
        self.k_star = np.array(self.k_star, float)
        self.depth = np.array(self.depth)
        self.answer_score = np.array(self.answer_score)

    def __len__(self):
        return len(self.ids)

    def part(self, idx):
        """(score_lists, k_stars) of a subset, the input of `clink.fit`."""
        return [self.scores[i] for i in idx], [self.k_star[i] for i in idx]
