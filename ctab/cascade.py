"""
ctab.cascade
============
Margin-Gated Confidence Cascade and Selective Escalation Router.
"""

import numpy as np

class MarginGatedRouter:
    """
    Evaluates top-1/top-2 prediction margins against learned confidence thresholds.
    Escalates uncertain alerts to higher-tier models while maintaining low benign false escalation.
    """
    def __init__(self, margin_threshold=0.10, tau_abstain=0.12):
        self.margin_threshold = float(margin_threshold)
        self.tau_abstain = float(tau_abstain)

    def route(self, ranked_predictions, confidence_score=0.5):
        """
        Determines routing decision for an alert:
        - 'abstain': if confidence < tau_abstain or no valid candidate
        - 'escalate': if (top1 - top2) < margin_threshold
        - 'accept_local': local top1 accepted with high confidence
        """
        if not ranked_predictions or confidence_score < self.tau_abstain:
            return {"decision": "abstain", "candidate": None, "margin": 0.0}

        top1 = ranked_predictions[0]
        if top1.get("attack_id") is None:
            return {"decision": "abstain", "candidate": None, "margin": 0.0}

        top2 = ranked_predictions[1] if len(ranked_predictions) > 1 else None
        margin = float(top1.get("score", 0.0) - (top2.get("score", 0.0) if top2 else 0.0))

        if margin < self.margin_threshold:
            return {"decision": "escalate", "candidate": top1.get("attack_id"), "margin": round(margin, 4)}

        return {"decision": "accept_local", "candidate": top1.get("attack_id"), "margin": round(margin, 4)}

class HybridLLMCascade:
    """
    Cascaded execution wrapper combining local neuro-symbolic mapper and cloud LLM fallback.
    """
    def __init__(self, local_mapper, router=None, llm_fn=None):
        self.local_mapper = local_mapper
        self.router = router or MarginGatedRouter()
        self.llm_fn = llm_fn

    def predict(self, text):
        ranked = self.local_mapper.ranked(text, top_k=2, allow_abstain=True)
        conf = self.local_mapper.confidence(text) if hasattr(self.local_mapper, "confidence") else 0.5
        decision = self.router.route(ranked, confidence_score=conf)

        if decision["decision"] == "escalate" and self.llm_fn is not None:
            llm_pred = self.llm_fn(text)
            return llm_pred or decision["candidate"]
        elif decision["decision"] == "abstain":
            return None
        return decision["candidate"]


class InvariantStageCascade:
    """
    Window-size-invariant Stage-3 / Stage-8 cascade gate.
    Uses calib-fitted (theta_3, theta_8) and strictly forbids n_events, raw node count,
    or raw edge count in escalation gating.
    """
    def __init__(self, theta_3=0.10, theta_8=0.45):
        self.theta_3 = float(theta_3)
        self.theta_8 = float(theta_8)

    @classmethod
    def fit_on_calib(cls, calib_records, target_benign_fer=0.05, min_malicious_recall=0.75):
        from .risk import fit_stage3_stage8_thresholds
        fitted = fit_stage3_stage8_thresholds(
            calib_records,
            target_benign_fer=target_benign_fer,
            min_malicious_recall=min_malicious_recall,
        )
        inst = cls(theta_3=fitted["theta_3"], theta_8=fitted["theta_8"])
        inst.fit_summary_ = fitted
        return inst

    def decide_window(self, window_signals: dict) -> dict:
        from .risk import gate_stage8_escalation
        s8 = gate_stage8_escalation(window_signals, theta_8=self.theta_8)
        f = s8["features"]
        stage3_uncertain = (f["max_top1_conf"] >= 0.55 and f["mean_top2_margin"] < self.theta_3)
        escalate = bool(s8["escalate"] or stage3_uncertain)
        return {
            "escalate": escalate,
            "stage8_score": s8["stage8_score"],
            "stage3_uncertain": stage3_uncertain,
            "theta_3": self.theta_3,
            "theta_8": self.theta_8,
            "features": f,
        }
