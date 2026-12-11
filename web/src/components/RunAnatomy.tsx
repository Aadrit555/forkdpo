import { useState } from "react";

interface WorkflowStep {
  num: string;
  title: string;
  description: string;
  invariantTitle: string;
  invariantBody: string;
  diagram: string[];
}

const STEPS: WorkflowStep[] = [
  {
    num: "01",
    title: "Capture the failed run",
    description: "Keep the original trajectory as the baseline.",
    invariantTitle: "Same state. Separate continuations.",
    invariantBody:
      "Each branch starts from the same verified state, so the replay can isolate the effect of changing a decision.",
    diagram: [
      "snapshot\u2080",
      "    |",
      "    +-- branch A  [hash matches]",
      "    |",
      "    +-- branch B  [hash matches]",
    ],
  },
  {
    num: "02",
    title: "Locate the divergence",
    description: "Find the earliest decision where the run went off course.",
    invariantTitle: "Verified prefix. Earliest wrong turn.",
    invariantBody:
      "Compare turn snapshots at identical BLAKE3 state hashes, or isolate the first error or premature stop.",
    diagram: [
      "turn 0  [get_ticket]    -> ok",
      "turn 1  [premature_stop] -> fork",
      "    |",
      "    +-- snapshot\u2081 captured",
    ],
  },
  {
    num: "03",
    title: "Restore and verify",
    description:
      "Restore the SQLite snapshot into isolated branches and verify the BLAKE3 state hash.",
    invariantTitle: "SQLite online backup. Hash-checked.",
    invariantBody:
      "Every branch restores into its own database file and checks restored.state_hash() == snapshot.content_hash.",
    diagram: [
      "snapshot\u2080 (blake3: 455ee3a5...)",
      "    |",
      "    +-- branch A/env.db  [verified]",
      "    |",
      "    +-- branch B/env.db  [verified]",
    ],
  },
  {
    num: "04",
    title: "Replay alternatives",
    description:
      "Test different actions through counterfactual continuations.",
    invariantTitle: "Outcome-verified preference pairs.",
    invariantBody:
      "Score candidate continuations with Monte Carlo + Beta-Binomial posterior before exporting DPO pairs.",
    diagram: [
      "branch A (close_ticket)  -> 0/2 (0.0%)",
      "branch B (assign_ticket) -> 2/2 (100%)",
      "    |",
      "    +-- P(B > A) >= 0.80 -> export pair",
    ],
  },
];

export function RunAnatomy() {
  const [activeIndex, setActiveIndex] = useState(0);
  const active = STEPS[activeIndex];

  return (
    <section className="run-anatomy" data-node-id="2:5" data-name="Run anatomy">
      <div className="workflow-intro" data-node-id="2:55" data-name="Workflow introduction">
        <div className="section-heading" data-node-id="2:56" data-name="Section heading">
          <p className="eyebrow-mono" data-node-id="2:57">
            {"01  /  WORKFLOW"}
          </p>
          <h2 className="display-title" data-node-id="2:58">
            Go back to the
            <br />
            first wrong turn.
          </h2>
        </div>
        <div className="workflow-summary" data-node-id="2:59" data-name="Workflow summary">
          <p data-node-id="2:60">
            A failed trajectory tells you what happened. An isolated replay lets you test what a
            different decision would have changed.
          </p>
        </div>
      </div>

      <div className="replay-walkthrough" data-node-id="2:61" data-name="Replay walkthrough">
        <div className="decision-steps" data-node-id="2:62" data-name="Decision replay steps">
          {STEPS.map((step, idx) => (
            <div key={step.num}>
              <div className="rule" />
              <button
                type="button"
                className="step-row"
                data-active={idx === activeIndex}
                onClick={() => setActiveIndex(idx)}
              >
                <p className="step-num">{step.num}</p>
                <div className="step-body">
                  <p className="step-title">{step.title}</p>
                  <p className="step-desc">{step.description}</p>
                </div>
              </button>
            </div>
          ))}
          <div className="rule" />
        </div>

        <aside className="snapshot-card" data-node-id="2:88" data-name="Snapshot invariant">
          <div className="invariant-header" data-node-id="2:89" data-name="Invariant index">
            <p className="invariant-label" data-node-id="2:90">
              {"::  SNAPSHOT INVARIANT"}
            </p>
            <p className="invariant-fig" data-node-id="2:91">
              FIG. 02
            </p>
          </div>
          <div className="rule" data-node-id="2:92" />
          <pre className="invariant-diagram" data-node-id="2:93">
            {active.diagram.join("\n")}
          </pre>
          <div className="invariant-copy" data-node-id="2:94" data-name="Invariant explanation">
            <p className="invariant-copy-title" data-node-id="2:95">
              {active.invariantTitle}
            </p>
            <p className="invariant-copy-body" data-node-id="2:96">
              {active.invariantBody}
            </p>
          </div>
        </aside>
      </div>
    </section>
  );
}
