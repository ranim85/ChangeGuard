"""Interactive demo (Gradio).

    python app/demo.py            # http://localhost:7860
"""
from __future__ import annotations

import os

import gradio as gr
import pandas as pd

from changeguard.inference import ChangeRiskPredictor, LogAnomalyDetector

JIT_DIR = os.getenv("CHANGEGUARD_JIT_DIR", "artifacts/jit")
LOG_CKPT = os.getenv("CHANGEGUARD_LOG_CKPT", "artifacts/logs/logkey_gru.pt")
predictor = ChangeRiskPredictor(JIT_DIR)
detector = LogAnomalyDetector(LOG_CKPT)

EXAMPLES = [
    ["Fix typo in javadoc", 2, 2, 1, 1, 1, 50, 120, 800],
    ["HBASE-21234 Rewrite region split procedure and add async retry on failover",
     950, 310, 24, 9, 3, 6, 4, 25],
    ["Revert \"Upgrade netty to 4.1\" because of memory leak in tests", 120, 400, 8, 4, 2, 15, 30, 300],
]


def score_change(message, la, ld, nf, nd, ns, ndev, age, aexp):
    metrics = {"la": la, "ld": ld, "nf": nf, "nd": nd, "ns": ns, "ent": min(nf, 8) ** 0.5,
               "ndev": ndev, "age": age, "nuc": ndev * 2, "aexp": aexp, "arexp": aexp * 0.6,
               "asexp": aexp * 0.4, "fix": float("fix" in message.lower())}
    r = predictor.predict(message, metrics)
    badge = {"HIGH": "🔴 HIGH", "MEDIUM": "🟠 MEDIUM", "LOW": "🟢 LOW"}[r.level]
    summary = (f"### {badge} risk\n**P(bug-inducing) = {r.probability:.2f}** "
               f"(decision threshold {r.threshold:.2f})")
    attn = pd.DataFrame([(t, round(w, 3)) for t, w in r.top_tokens], columns=["token", "attention"])
    return summary, attn


def score_logs(text):
    keys = [int(t) for t in text.replace(",", " ").split() if t.strip().isdigit()]
    res = detector.score(keys)
    verdict = "🚨 **Anomalous session**" if res["anomalous"] else "✅ **Normal session**"
    rows = [{"position": i, "event_key": k, "p(event)": p,
             "flag": "⚠️ unexpected" if i in res["unexpected_positions"] else ""}
            for i, (k, p) in enumerate(zip(keys, res["event_probabilities"]))]
    return f"{verdict} (top-g = {res['top_g']})", pd.DataFrame(rows)


with gr.Blocks(title="ChangeGuard") as demo:
    gr.Markdown("# 🛡️ ChangeGuard\nGRU-based assistant for change risk review and "
                "delivery-log anomaly detection.")
    with gr.Tab("Change risk review"):
        with gr.Row():
            with gr.Column():
                msg = gr.Textbox(label="Commit message", lines=3)
                with gr.Row():
                    la = gr.Number(label="Lines added", value=120)
                    ld = gr.Number(label="Lines deleted", value=40)
                    nf = gr.Number(label="Files", value=5)
                with gr.Row():
                    nd = gr.Number(label="Directories", value=3)
                    ns = gr.Number(label="Subsystems", value=1)
                    ndev = gr.Number(label="Prior developers on files", value=6)
                with gr.Row():
                    age = gr.Number(label="Days since files last changed", value=20)
                    aexp = gr.Number(label="Author experience (commits)", value=150)
                btn = gr.Button("Assess risk", variant="primary")
            with gr.Column():
                out = gr.Markdown()
                attn = gr.Dataframe(label="Message tokens the BiGRU attended to")
        btn.click(score_change, [msg, la, ld, nf, nd, ns, ndev, age, aexp], [out, attn])
        gr.Examples(EXAMPLES, [msg, la, ld, nf, nd, ns, ndev, age, aexp])
    with gr.Tab("Log anomaly detection"):
        keys = gr.Textbox(label="Log event keys (HDFS templates 1-28)",
                          value="5 5 5 22 11 9 11 9 11 9 26 26 26 23 23 23 21 21 21")
        btn2 = gr.Button("Analyse session", variant="primary")
        verdict = gr.Markdown()
        table = gr.Dataframe()
        btn2.click(score_logs, keys, [verdict, table])
        gr.Examples([["5 5 5 22 11 9 11 9 11 9 26 26 26 23 23 23 21 21 21"],
                     ["5 22 5 5 7 11 9 11 9 11 9 26 26 26 2 3"]], keys)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
